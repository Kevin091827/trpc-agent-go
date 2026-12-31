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
	"sort"
	"strings"
	"sync"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/modelcontext"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/tool"
)

const collectorStateKey = "__trpc_agent_internal_context_usage_collector__"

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
	text     string
	messages []model.Message
}

type messagesFingerprint struct {
	count      int
	totalBytes int
	firstRole  model.Role
	lastRole   model.Role
}

// Collector 用于在单次 LLM 调用步骤内收集各阶段的上下文增量贡献并生成最终统计快照。
type Collector struct {
	mu           sync.Mutex
	cfg          agent.ContextUsageConfig
	callIndex    int
	entries      []rawEntry
	beforeSnap   *model.ContextWindowUsage
	fingerprint  messagesFingerprint
	toolInjToken int
	finalized    bool
}

// Attach 创建新的 Collector 并挂载到 Invocation 上，仅在启用追踪时生效。
func Attach(inv *agent.Invocation, cfg agent.ContextUsageConfig, callIndex int) *Collector {
	if inv == nil || !cfg.Enabled {
		return nil
	}
	c := &Collector{
		cfg:       cfg,
		callIndex: callIndex,
	}
	inv.SetState(collectorStateKey, c)
	return c
}

// FromInvocation 从 Invocation 中获取当前生效的 Collector；未开启追踪时返回 nil。
func FromInvocation(inv *agent.Invocation) *Collector {
	if inv == nil {
		return nil
	}
	c, ok := agent.GetStateValue[*Collector](inv, collectorStateKey)
	if !ok {
		return nil
	}
	return c
}

// Detach 从 Invocation 中移除当前步骤的 Collector。
func Detach(inv *agent.Invocation) {
	if inv == nil {
		return
	}
	inv.DeleteState(collectorStateKey)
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
// 该增量会计入指定的 cat/source，并从 conversation_messages/history 中扣除，避免重复统计。
func (c *Collector) RecordToolResultInjection(cat model.ContextCategory, source, detail, addedText string) {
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
		text:     addedText,
	})
}

// RequestSnapshot 记录 BeforeModel 插件执行前的轻量请求状态，用于在不拷贝整个请求的情况下计算插件增量。
type RequestSnapshot struct {
	msgCount  int
	sysIndex  int
	sysLen    int
	sysPrefix string
	sysSuffix string
}

// SnapshotRequest 在插件 BeforeModel 回调执行前采集轻量请求快照。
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
			snap.sysLen = len(req.Messages[i].Content)
			break
		}
	}
	return snap
}

// RecordPluginDelta 根据前后快照对比，将 BeforeModel 插件对请求消息的增量修改归因到对应分类。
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

	// 场景 2：插件扩展了既有系统消息的内容。
	if before.sysIndex >= 0 && before.sysIndex < len(req.Messages) &&
		req.Messages[before.sysIndex].Role == model.RoleSystem {
		afterLen := len(req.Messages[before.sysIndex].Content)
		if afterLen > before.sysLen {
			delta := afterLen - before.sysLen
			content := req.Messages[before.sysIndex].Content
			// 提取与增量字节长度匹配的片段用于本地 Token 估算（兼容前置插入或尾部追加两种写法）。
			added := content[:delta]
			if strings.HasPrefix(added, "\n\n") || !strings.HasSuffix(content, added) {
				added = strings.TrimSpace(added)
			}
			if added == "" && delta <= len(content) {
				added = content[len(content)-delta:]
			}
			c.RecordText(category, source, pluginName, added)
		}
	}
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
	toolResultInjTokens := 0
	hasHistorySegment := false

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
				toolResultInjTokens += t
			}
		}
		if tokens <= 0 {
			continue
		}
		if e.category == model.ContextCategoryConversation && e.source == "history" {
			hasHistorySegment = true
		}
		segments = append(segments, model.ContextSegment{
			Category:        e.category,
			Source:          e.source,
			Detail:          e.detail,
			EstimatedTokens: tokens,
		})
	}

	// 从 history 中扣除已物化到 tool result 里的 Skill 正文 Token，避免重复统计。
	if toolResultInjTokens > 0 && hasHistorySegment {
		remaining := toolResultInjTokens
		for i := len(segments) - 1; i >= 0 && remaining > 0; i-- {
			if segments[i].Category == model.ContextCategoryConversation && segments[i].Source == "history" {
				if segments[i].EstimatedTokens >= remaining {
					segments[i].EstimatedTokens -= remaining
					remaining = 0
				} else {
					remaining -= segments[i].EstimatedTokens
					segments[i].EstimatedTokens = 0
				}
			}
		}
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
	c.toolInjToken = toolResultInjTokens
	return usage
}

// FinalizeAfterModel 在收到模型响应后完成最终快照构建：
// 1. 检测模型适配器内部是否触发了 EnableTokenTailoring 裁剪，并在必要时重算对话消息分段；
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

	// 检测模型适配器是否在 GenerateContent 内部原地裁剪了 req.Messages。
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

	// Token Tailoring 策略始终保留头部系统消息，仅裁剪非 system 的对话轮次。
	nonSys := make([]model.Message, 0, len(messages))
	for _, msg := range messages {
		if msg.Role != model.RoleSystem {
			nonSys = append(nonSys, msg)
		}
	}

	tailoredTokens := 0
	if len(nonSys) > 0 {
		if t, err := counter.CountTokensRange(ctx, nonSys, 0, len(nonSys)); err == nil {
			tailoredTokens = t
		}
	}
	if c.toolInjToken > 0 && tailoredTokens > c.toolInjToken {
		tailoredTokens -= c.toolInjToken
	}

	// 保留非对话分段以及注入在系统消息中的摘要/记忆/召回分段，将可被裁剪的对话历史替换为裁剪后的实际统计值。
	kept := make([]model.ContextSegment, 0, len(usage.Segments))
	for _, seg := range usage.Segments {
		if seg.Category == model.ContextCategoryConversation &&
			seg.Source != "preload_memory" &&
			seg.Source != "session_summary" &&
			seg.Source != "preload_session_recall" {
			continue
		}
		kept = append(kept, seg)
	}
	if tailoredTokens > 0 {
		kept = append(kept, model.ContextSegment{
			Category:        model.ContextCategoryConversation,
			Source:          "history",
			Detail:          "tailored",
			EstimatedTokens: tailoredTokens,
		})
	}
	usage.Segments = kept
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
	order := make([]segKey, 0, len(in))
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
		order = append(order, k)
		out = append(out, seg)
	}
	_ = order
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

func computeFingerprint(messages []model.Message) messagesFingerprint {
	fp := messagesFingerprint{count: len(messages)}
	if len(messages) == 0 {
		return fp
	}
	fp.firstRole = messages[0].Role
	fp.lastRole = messages[len(messages)-1].Role
	for i := range messages {
		fp.totalBytes += len(messages[i].Content) + len(messages[i].ReasoningContent)
		for j := range messages[i].ToolCalls {
			fp.totalBytes += len(messages[i].ToolCalls[j].Function.Arguments)
		}
	}
	return fp
}
