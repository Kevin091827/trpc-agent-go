//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

// Package contextusage 负责追踪单次 LLM 调用的提示词来源分段（Provenance），
// 并计算结构化的 ContextWindowUsage 上下文窗口占用分布。
package contextusage

import (
	"context"
	"encoding/binary"
	"hash/fnv"
	"sort"
	"strings"
	"sync"
	"unicode/utf8"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/modelcontext"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/tool"
)

type entryKind int

const (
	entryKindText entryKind = iota
	entryKindMessages
	entryKindToolResultInjection
)

type rawEntry struct {
	kind     entryKind
	category model.ContextCategory
	source   string
	detail   string
	toolID   string
	text     string
	messages []model.Message
}

type trackedToolInjection struct {
	category model.ContextCategory
	source   string
	detail   string
	toolID   string
	text     string
	tokens   int
}

type trackedUserSummary struct {
	text   string
	tokens int
}

// Collector 用于在单次 LLM 调用步骤内收集各阶段的上下文增量贡献并生成最终统计快照。
type Collector struct {
	mu            sync.Mutex
	cfg           agent.ContextUsageConfig
	callIndex     int
	entries       []rawEntry
	beforeSnap    *model.ContextWindowUsage
	fingerprint   uint64
	toolInjects   []trackedToolInjection
	userSummaries []trackedUserSummary
	finalized     bool
}

// Attach 创建新的 Collector 并以无锁原子指针挂载到 Invocation 上，仅在启用追踪时生效。
func Attach(inv *agent.Invocation, cfg agent.ContextUsageConfig, callIndex int) *Collector {
	if inv == nil || !cfg.Enabled {
		return nil
	}
	c := &Collector{
		cfg:       cfg,
		callIndex: callIndex,
	}
	inv.SetContextUsageCollector(c)
	return c
}

// FromInvocation 以无锁方式从 Invocation 中获取当前生效的 Collector；未开启追踪时零开销返回 nil。
func FromInvocation(inv *agent.Invocation) *Collector {
	if inv == nil {
		return nil
	}
	raw := inv.ContextUsageCollector()
	if raw == nil {
		return nil
	}
	c, _ := raw.(*Collector)
	return c
}

// Detach 从 Invocation 中移除当前步骤的 Collector。
func Detach(inv *agent.Invocation) {
	if inv == nil {
		return
	}
	inv.SetContextUsageCollector(nil)
}

// Config 返回当前 Collector 生效的 ContextUsageConfig。
func (c *Collector) Config() agent.ContextUsageConfig {
	if c == nil {
		return agent.ContextUsageConfig{}
	}
	return c.cfg
}

// Checkpoint 返回当前已记录的分段数量，配合 Restore 用于同步上下文压缩重建时回滚。
func (c *Collector) Checkpoint() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}

// Restore 将已记录的分段回滚到指定的 Checkpoint 位置，避免重建请求时重复累计。
func (c *Collector) Restore(cp int) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if cp < 0 {
		cp = 0
	}
	if cp < len(c.entries) {
		c.entries = c.entries[:cp]
	}
}

// RecordText 记录一段注入到提示词中的文本内容（通常合并写入 RoleSystem 消息）。
func (c *Collector) RecordText(cat model.ContextCategory, source, detail, text string) {
	if c == nil || text == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = append(c.entries, rawEntry{
		kind:     entryKindText,
		category: cat,
		source:   source,
		detail:   detail,
		text:     text,
	})
}

// RecordMessages 记录一条或多条完整的对话消息贡献。
func (c *Collector) RecordMessages(cat model.ContextCategory, source, detail string, msgs []model.Message) {
	if c == nil || len(msgs) == 0 {
		return
	}
	copied := make([]model.Message, len(msgs))
	copy(copied, msgs)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = append(c.entries, rawEntry{
		kind:     entryKindMessages,
		category: cat,
		source:   source,
		detail:   detail,
		messages: copied,
	})
}

// RecordToolResultInjection 记录注入到既有工具返回消息中的增量文本（例如 SkillsLoadedContentInToolResults 模式）。
// toolID 用于在模型侧触发 EnableTokenTailoring 裁剪后判断该工具消息是否仍被保留。
func (c *Collector) RecordToolResultInjection(
	cat model.ContextCategory,
	source string,
	detail string,
	toolID string,
	addedText string,
) {
	if c == nil || addedText == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = append(c.entries, rawEntry{
		kind:     entryKindToolResultInjection,
		category: cat,
		source:   source,
		detail:   detail,
		toolID:   toolID,
		text:     addedText,
	})
}

// RequestSnapshot 记录 BeforeModel 插件执行前的轻量请求状态，用于精确提取插件增量文本。
type RequestSnapshot struct {
	msgCount   int
	sysIndex   int
	sysContent string
}

// SnapshotRequest 在插件 BeforeModel 回调执行前采集轻量请求快照（string 仅复制 16 字节头，无堆拷贝）。
func SnapshotRequest(req *model.Request) RequestSnapshot {
	if req == nil {
		return RequestSnapshot{}
	}
	snap := RequestSnapshot{
		msgCount: len(req.Messages),
		sysIndex: -1,
	}
	for i := range req.Messages {
		if req.Messages[i].Role == model.RoleSystem {
			snap.sysIndex = i
			snap.sysContent = req.Messages[i].Content
			break
		}
	}
	return snap
}

// RecordPluginDelta 根据前后快照对比，将 BeforeModel 插件对请求消息的增量修改精确归因到对应分类。
func (c *Collector) RecordPluginDelta(
	pluginName string,
	category model.ContextCategory,
	source string,
	before RequestSnapshot,
	req *model.Request,
) {
	if c == nil || req == nil {
		return
	}
	if category == "" {
		category = model.ContextCategorySkillsMCPPlugin
	}
	if source == "" {
		source = "plugin_prompt"
	}

	// 场景 1：插件前置或追加了新的消息。
	if len(req.Messages) > before.msgCount {
		addedCount := len(req.Messages) - before.msgCount
		// 大多数插件（如 GlobalInstruction）在原本无系统消息时会在首部插入一条 RoleSystem 消息。
		if before.sysIndex < 0 && req.Messages[0].Role == model.RoleSystem {
			c.RecordText(category, source, pluginName, req.Messages[0].Content)
			return
		}
		c.RecordMessages(category, source, pluginName, req.Messages[len(req.Messages)-addedCount:])
		return
	}

	// 场景 2：插件修改了既有系统消息的内容。
	if before.sysIndex >= 0 && before.sysIndex < len(req.Messages) &&
		req.Messages[before.sysIndex].Role == model.RoleSystem {
		after := req.Messages[before.sysIndex].Content
		if after == before.sysContent {
			return
		}
		added := extractInsertedText(before.sysContent, after)
		if added != "" {
			c.RecordText(category, source, pluginName, added)
		}
	}
}

// extractInsertedText 按 UTF-8 rune 边界精确提取 after 相对 before 新增的文本片段，
// 支持末尾追加、头部前置、中间插入或替换场景。
func extractInsertedText(before, after string) string {
	if after == "" || after == before {
		return ""
	}
	if before == "" {
		return strings.TrimSpace(after)
	}
	if strings.HasPrefix(after, before) {
		return strings.TrimSpace(after[len(before):])
	}
	if strings.HasSuffix(after, before) {
		return strings.TrimSpace(after[:len(after)-len(before)])
	}

	// 一般情况（中间插入或局部替换）：按完整 UTF-8 rune 找公共前缀与公共后缀。
	prefixBytes := 0
	for prefixBytes < len(before) && prefixBytes < len(after) {
		rb, sb := utf8.DecodeRuneInString(before[prefixBytes:])
		ra, sa := utf8.DecodeRuneInString(after[prefixBytes:])
		if rb != ra || sb != sa {
			break
		}
		prefixBytes += sb
	}

	suffixBytes := 0
	remBefore := len(before) - prefixBytes
	remAfter := len(after) - prefixBytes
	for suffixBytes < remBefore && suffixBytes < remAfter {
		rb, sb := utf8.DecodeLastRuneInString(before[:len(before)-suffixBytes])
		ra, sa := utf8.DecodeLastRuneInString(after[:len(after)-suffixBytes])
		if rb != ra || sb != sa {
			break
		}
		suffixBytes += sb
	}

	end := len(after) - suffixBytes
	if end <= prefixBytes {
		return ""
	}
	return strings.TrimSpace(after[prefixBytes:end])
}

// FinalizeBeforeModel 在全部 RequestProcessor 和 BeforeModel 回调完成后生成调用前的估算快照。
func (c *Collector) FinalizeBeforeModel(
	ctx context.Context,
	inv *agent.Invocation,
	callModel model.Model,
	req *model.Request,
) *model.ContextWindowUsage {
	if c == nil || req == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	counter := c.cfg.TokenCounter
	if counter == nil {
		counter = model.NewSimpleTokenCounter()
	}

	contextWindow := resolveContextWindow(inv, callModel)
	modelName := ""
	if callModel != nil {
		modelName = callModel.Info().Name
	}

	segments := make([]model.ContextSegment, 0, len(c.entries)+len(req.Tools))
	c.toolInjects = c.toolInjects[:0]
	c.userSummaries = c.userSummaries[:0]

	for _, e := range c.entries {
		var tokens int
		switch e.kind {
		case entryKindText:
			t, err := counter.CountTokens(ctx, model.Message{
				Role:    model.RoleSystem,
				Content: e.text,
			})
			if err == nil {
				tokens = t
			}
			if tokens > 0 && e.category == model.ContextCategoryConversation &&
				e.source == "session_summary" && e.detail == "user" {
				c.userSummaries = append(c.userSummaries, trackedUserSummary{
					text:   e.text,
					tokens: tokens,
				})
			}
		case entryKindMessages:
			if len(e.messages) > 0 {
				t, err := counter.CountTokensRange(ctx, e.messages, 0, len(e.messages))
				if err == nil {
					tokens = t
				}
			}
		case entryKindToolResultInjection:
			t, err := counter.CountTokens(ctx, model.Message{
				Role:    model.RoleTool,
				Content: e.text,
			})
			if err == nil {
				tokens = t
			}
			if tokens > 0 {
				c.toolInjects = append(c.toolInjects, trackedToolInjection{
					category: e.category,
					source:   e.source,
					detail:   e.detail,
					toolID:   e.toolID,
					text:     e.text,
					tokens:   tokens,
				})
			}
		}
		if tokens <= 0 {
			continue
		}
		segments = append(segments, model.ContextSegment{
			Category:        e.category,
			Source:          e.source,
			Detail:          e.detail,
			EstimatedTokens: tokens,
		})
	}

	// 兜底逻辑：若未经过标准 Processor 埋点但请求中存在消息，则按消息角色直接归类统计。
	if len(c.entries) == 0 && len(req.Messages) > 0 {
		segments = appendFallbackMessageSegments(ctx, counter, req.Messages, segments)
	}

	// 按工具来源元数据统计 req.Tools 的 JSON Schema Token 占用。
	if len(req.Tools) > 0 {
		segments = appendToolSegments(ctx, counter, req.Tools, segments)
	}

	// 合并 (Category, Source, Detail) 相同的分段，使输出结构更整洁。
	segments = mergeSegments(segments)

	usage := &model.ContextWindowUsage{
		ModelName:       modelName,
		LLMCallIndex:    c.callIndex,
		Phase:           model.ContextUsagePhaseBeforeModel,
		ContextWindow:   contextWindow,
		CalibrationMode: c.cfg.CalibrationMode,
		Segments:        segments,
	}
	usage.Recompute()

	c.beforeSnap = usage.Clone()
	c.fingerprint = computeFingerprint(req.Messages)
	return usage
}

// FinalizeAfterModel 在收到模型响应后完成最终快照构建：
// 1. 通过内容哈希指纹检测模型适配器内部是否触发了 EnableTokenTailoring 裁剪，并在必要时精确重算留存分段；
// 2. 结合模型真实返回的 Usage.PromptTokens 执行对齐校准。
func (c *Collector) FinalizeAfterModel(
	ctx context.Context,
	req *model.Request,
	resp *model.Response,
) *model.ContextWindowUsage {
	if c == nil || c.beforeSnap == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	usage := c.beforeSnap.Clone()
	usage.Phase = model.ContextUsagePhaseAfterModel

	// 通过全量消息内容 FNV-1a 哈希检测模型适配器是否在 GenerateContent 内部修改了 req.Messages。
	if req != nil {
		afterFP := computeFingerprint(req.Messages)
		if afterFP != c.fingerprint {
			usage.Tailored = true
			c.recomputeTailoredConversation(ctx, usage, req.Messages)
		}
	}

	if resp != nil && resp.Usage != nil && resp.Usage.PromptTokens > 0 {
		usage.PromptTokens = resp.Usage.PromptTokens
	}
	usage.Recompute()
	c.finalized = true
	return usage
}

// IsFinalized 返回当前步骤是否已完成 AfterModel 阶段的最终校准。
func (c *Collector) IsFinalized() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.finalized
}

func (c *Collector) recomputeTailoredConversation(
	ctx context.Context,
	usage *model.ContextWindowUsage,
	messages []model.Message,
) {
	counter := c.cfg.TokenCounter
	if counter == nil {
		counter = model.NewSimpleTokenCounter()
	}

	// Token Tailoring 策略保留头部系统消息，仅裁剪非 system 的对话轮次。
	nonSys := make([]model.Message, 0, len(messages))
	survivingToolMsgs := make(map[string]string)
	var survivingUserContents []string
	var survivingToolContents []string
	for _, msg := range messages {
		if msg.Role == model.RoleSystem {
			continue
		}
		nonSys = append(nonSys, msg)
		if msg.Role == model.RoleTool {
			if msg.ToolID != "" {
				survivingToolMsgs[msg.ToolID] = msg.Content
			}
			survivingToolContents = append(survivingToolContents, msg.Content)
		} else if msg.Role == model.RoleUser {
			survivingUserContents = append(survivingUserContents, msg.Content)
		}
	}

	tailoredTokens := 0
	if len(nonSys) > 0 {
		if t, err := counter.CountTokensRange(ctx, nonSys, 0, len(nonSys)); err == nil {
			tailoredTokens = t
		}
	}

	// 计算哪些 tool-result 注入的 Skill 正文仍留在裁剪后的消息中，
	// 仅保留仍存留的注入分段并从 tailoredTokens 中扣除对应 Token，避免重复统计或残留已被裁掉的 Skill。
	type segKey struct {
		cat    model.ContextCategory
		source string
		detail string
	}
	injectedTotals := make(map[segKey]int, len(c.toolInjects))
	survivingInjected := make(map[segKey]int, len(c.toolInjects))
	survivingInjectTokens := 0
	for _, inj := range c.toolInjects {
		k := segKey{cat: inj.category, source: inj.source, detail: inj.detail}
		injectedTotals[k] += inj.tokens

		survived := false
		if inj.toolID != "" {
			if content, ok := survivingToolMsgs[inj.toolID]; ok && strings.Contains(content, inj.text) {
				survived = true
			}
		} else {
			for _, tc := range survivingToolContents {
				if strings.Contains(tc, inj.text) {
					survived = true
					break
				}
			}
		}
		if survived {
			survivingInjected[k] += inj.tokens
			survivingInjectTokens += inj.tokens
		}
	}

	// 计算用户模式注入的 session_summary 是否仍留存在裁剪后的用户消息中。
	survivingUserSummaryTokens := 0
	for _, us := range c.userSummaries {
		for _, uc := range survivingUserContents {
			if strings.Contains(uc, us.text) {
				survivingUserSummaryTokens += us.tokens
				break
			}
		}
	}

	kept := make([]model.ContextSegment, 0, len(usage.Segments))
	for _, seg := range usage.Segments {
		if seg.Category == model.ContextCategoryConversation {
			// 仅保留位于系统消息中的记忆、召回及 system 模式摘要；
			// user 模式摘要与历史轮次按裁剪后实际留存情况重新归因。
			if seg.Source == "preload_memory" ||
				seg.Source == "preload_session_recall" ||
				(seg.Source == "session_summary" && seg.Detail != "user") {
				kept = append(kept, seg)
			}
			continue
		}
		// 若分段包含 tool-result 注入内容，将已被裁掉的注入量扣除。
		k := segKey{cat: seg.Category, source: seg.Source, detail: seg.Detail}
		if origInj, ok := injectedTotals[k]; ok {
			dropped := origInj - survivingInjected[k]
			if dropped > 0 {
				seg.EstimatedTokens -= dropped
			}
			if seg.EstimatedTokens <= 0 {
				continue
			}
		}
		kept = append(kept, seg)
	}

	if survivingUserSummaryTokens > 0 {
		kept = append(kept, model.ContextSegment{
			Category:        model.ContextCategoryConversation,
			Source:          "session_summary",
			Detail:          "user",
			EstimatedTokens: survivingUserSummaryTokens,
		})
	}

	// 从非 system 消息总 Token 中扣除已单独归因的留存 Skill 注入与留存 user 模式摘要，剩余部分归入 history。
	historyTokens := tailoredTokens - survivingInjectTokens - survivingUserSummaryTokens
	if historyTokens < 0 {
		historyTokens = 0
	}
	if historyTokens > 0 {
		kept = append(kept, model.ContextSegment{
			Category:        model.ContextCategoryConversation,
			Source:          "history",
			Detail:          "tailored",
			EstimatedTokens: historyTokens,
		})
	}
	usage.Segments = mergeSegments(kept)
}

func appendFallbackMessageSegments(
	ctx context.Context,
	counter model.TokenCounter,
	messages []model.Message,
	segments []model.ContextSegment,
) []model.ContextSegment {
	sysTokens := 0
	convTokens := 0
	for _, msg := range messages {
		t, err := counter.CountTokens(ctx, msg)
		if err != nil || t <= 0 {
			continue
		}
		if msg.Role == model.RoleSystem {
			sysTokens += t
		} else {
			convTokens += t
		}
	}
	if sysTokens > 0 {
		segments = append(segments, model.ContextSegment{
			Category:        model.ContextCategorySystemPrompt,
			Source:          "system_message",
			EstimatedTokens: sysTokens,
		})
	}
	if convTokens > 0 {
		segments = append(segments, model.ContextSegment{
			Category:        model.ContextCategoryConversation,
			Source:          "history",
			EstimatedTokens: convTokens,
		})
	}
	return segments
}

func appendToolSegments(
	ctx context.Context,
	counter model.TokenCounter,
	tools map[string]tool.Tool,
	segments []model.ContextSegment,
) []model.ContextSegment {
	names := make([]string, 0, len(tools))
	for name := range tools {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		t := tools[name]
		if t == nil {
			continue
		}
		decl := t.Declaration()
		if decl == nil {
			continue
		}
		tokens, err := model.CountToolTokens(ctx, counter, decl)
		if err != nil || tokens <= 0 {
			continue
		}
		meta := tool.MetadataOf(t)
		cat, src := classifyTool(meta)
		segments = append(segments, model.ContextSegment{
			Category:        cat,
			Source:          src,
			Detail:          meta.Group,
			EstimatedTokens: tokens,
		})
	}
	return segments
}

func classifyTool(meta tool.ToolMetadata) (model.ContextCategory, string) {
	switch meta.Source {
	case tool.SourceMCP:
		return model.ContextCategorySkillsMCPPlugin, "mcp_tools"
	case tool.SourceSkill:
		return model.ContextCategorySkillsMCPPlugin, "skill_tools"
	case tool.SourcePlugin:
		return model.ContextCategorySkillsMCPPlugin, "plugin_tools"
	case tool.SourceSubAgent:
		return model.ContextCategorySubAgentDefinitions, "subagent_tools"
	case tool.SourceKnowledge:
		return model.ContextCategoryToolDefinitions, "knowledge_tools"
	case tool.SourceWorkspace:
		return model.ContextCategoryToolDefinitions, "workspace_tools"
	case tool.SourceExternal:
		return model.ContextCategoryToolDefinitions, "external_tools"
	default:
		return model.ContextCategoryToolDefinitions, "function_tools"
	}
}

func mergeSegments(in []model.ContextSegment) []model.ContextSegment {
	if len(in) == 0 {
		return nil
	}
	type segKey struct {
		cat    model.ContextCategory
		source string
		detail string
	}
	index := make(map[segKey]int, len(in))
	out := make([]model.ContextSegment, 0, len(in))
	for _, seg := range in {
		if seg.EstimatedTokens <= 0 {
			continue
		}
		k := segKey{cat: seg.Category, source: seg.Source, detail: seg.Detail}
		if idx, exists := index[k]; exists {
			out[idx].EstimatedTokens += seg.EstimatedTokens
			continue
		}
		index[k] = len(out)
		out = append(out, seg)
	}
	return out
}

func resolveContextWindow(inv *agent.Invocation, callModel model.Model) int {
	if inv != nil {
		if w, ok := agent.ModelContextWindowFromRunOptions(&inv.RunOptions); ok && w > 0 {
			return w
		}
	}
	if callModel != nil {
		if w, ok := modelcontext.ResolveContextWindow(callModel); ok && w > 0 {
			return w
		}
	}
	return 0
}

// computeFingerprint 对消息序列计算 64 位 FNV-1a 内容指纹，用于精确检测任意长度/内容修改。
func computeFingerprint(messages []model.Message) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	writeLen := func(n int) {
		binary.LittleEndian.PutUint64(buf[:], uint64(n))
		_, _ = h.Write(buf[:])
	}
	writeStr := func(s string) {
		writeLen(len(s))
		if len(s) > 0 {
			_, _ = h.Write([]byte(s))
		}
	}
	writeLen(len(messages))
	for i := range messages {
		m := &messages[i]
		writeStr(string(m.Role))
		writeStr(m.Content)
		writeStr(m.ReasoningContent)
		writeStr(m.ToolID)
		writeStr(m.ToolName)
		writeLen(len(m.ContentParts))
		for j := range m.ContentParts {
			p := &m.ContentParts[j]
			writeStr(string(p.Type))
			if p.Text != nil {
				writeStr(*p.Text)
			}
		}
		writeLen(len(m.ToolCalls))
		for j := range m.ToolCalls {
			tc := &m.ToolCalls[j]
			writeStr(tc.ID)
			writeStr(tc.Type)
			writeStr(tc.Function.Name)
			writeLen(len(tc.Function.Arguments))
			if len(tc.Function.Arguments) > 0 {
				_, _ = h.Write(tc.Function.Arguments)
			}
		}
	}
	return h.Sum64()
}
