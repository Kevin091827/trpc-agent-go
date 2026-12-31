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
	"reflect"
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
	entryKindMessageDelta
	entryKindToolResultInjection
)

type rawEntry struct {
	kind     entryKind
	category model.ContextCategory
	source   string
	detail   string
	role     model.Role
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

type trackedNonSysMessage struct {
	category  model.ContextCategory
	source    string
	detail    string
	role      model.Role
	content   string
	partsText string
	toolID    string
	tokens    int
	isDelta   bool // true 表示追加到既有消息上的子串增量，允许多个插件共享同一条宿主消息
}

type trackedSysMessage struct {
	category model.ContextCategory
	source   string
	detail   string
	content  string
	tokens   int
}

type dynamicToolBinding struct {
	tool tool.Tool
	meta tool.ToolMetadata
}

type extensionToolMetadataResolver interface {
	ResolveExtensionToolMetadata(target tool.Tool) (tool.ToolMetadata, bool)
}

// Collector 用于在单次 LLM 调用步骤内收集各阶段的上下文增量贡献并生成最终统计快照。
type Collector struct {
	mu              sync.Mutex
	cfg             agent.ContextUsageConfig
	inv             *agent.Invocation
	callIndex       int
	entries         []rawEntry
	dynamicToolMeta map[string]dynamicToolBinding
	beforeSnap      *model.ContextWindowUsage
	fingerprint     uint64
	actualModel     model.Model
	actualRequest   *model.Request
	toolInjects     []trackedToolInjection
	userSummaries   []trackedUserSummary
	nonSysTracked   []trackedNonSysMessage
	sysTracked      []trackedSysMessage
	finalized       bool
}

// Attach 创建新的 Collector 并以无锁原子指针挂载到 Invocation 上，仅在启用追踪时生效。
func Attach(inv *agent.Invocation, cfg agent.ContextUsageConfig, callIndex int) *Collector {
	if inv == nil || !cfg.Enabled {
		return nil
	}
	c := &Collector{
		cfg:       cfg,
		inv:       inv,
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

// SetActualCall 记录实际成功响应的候选模型及其最终发送请求（用于 failover 等包装模型）。
// 采用首次写入优先（first-write-wins），确保嵌套 failover 场景下保留最内层实际执行的叶子模型与请求。
func (c *Collector) SetActualCall(m model.Model, req *model.Request) {
	if c == nil || m == nil {
		return
	}
	c.mu.Lock()
	if c.actualModel == nil {
		c.actualModel = m
		c.actualRequest = req
	}
	c.mu.Unlock()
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

// RecordMessageDelta 记录追加到既有非 System 消息正文或 ContentParts 中的文本增量。
func (c *Collector) RecordMessageDelta(
	cat model.ContextCategory,
	source string,
	detail string,
	role model.Role,
	toolID string,
	addedText string,
) {
	if c == nil || addedText == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = append(c.entries, rawEntry{
		kind:     entryKindMessageDelta,
		category: cat,
		source:   source,
		detail:   detail,
		role:     role,
		toolID:   toolID,
		text:     addedText,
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

type msgSnapshot struct {
	role      model.Role
	content   string
	partsText string
	toolID    string
}

// RequestSnapshot 记录 BeforeModel 插件或回调执行前的轻量请求快照，用于精确计算增删改差量。
type RequestSnapshot struct {
	msgs  []msgSnapshot
	tools map[string]tool.Tool
}

func joinContentPartsText(parts []model.ContentPart) string {
	if len(parts) == 0 {
		return ""
	}
	var b strings.Builder
	for i := range parts {
		if parts[i].Text != nil {
			b.WriteString(*parts[i].Text)
		}
	}
	return b.String()
}

// SnapshotRequest 在插件或 BeforeModel 回调执行前采集轻量请求快照（含 ContentParts 文本与工具实例）。
func SnapshotRequest(req *model.Request) RequestSnapshot {
	if req == nil {
		return RequestSnapshot{}
	}
	snap := RequestSnapshot{
		msgs: make([]msgSnapshot, len(req.Messages)),
	}
	for i := range req.Messages {
		snap.msgs[i] = msgSnapshot{
			role:      req.Messages[i].Role,
			content:   req.Messages[i].Content,
			partsText: joinContentPartsText(req.Messages[i].ContentParts),
			toolID:    req.Messages[i].ToolID,
		}
	}
	if len(req.Tools) > 0 {
		snap.tools = make(map[string]tool.Tool, len(req.Tools))
		for name, t := range req.Tools {
			snap.tools[name] = t
		}
	}
	return snap
}

func msgMatchesSnapshot(m model.Message, s msgSnapshot) bool {
	return m.Role == s.role &&
		m.Content == s.content &&
		m.ToolID == s.toolID &&
		joinContentPartsText(m.ContentParts) == s.partsText
}

func sameToolInstance(a, b tool.Tool) bool {
	if a == nil || b == nil {
		return a == b
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if !va.IsValid() || !vb.IsValid() || !va.Type().Comparable() || !vb.Type().Comparable() {
		return false
	}
	return a == b
}

// RecordPluginDelta 根据前后快照对比，将 BeforeModel 插件或回调对消息与工具的增删改精确归因到对应分类。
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

	// 1. 追踪插件在 BeforeModel 中动态新增或替换的工具（按实例绑定），同时清理已删除的工具记录。
	if pluginName != "" {
		c.mu.Lock()
		for name, t := range req.Tools {
			prev, existed := before.tools[name]
			if !existed || !sameToolInstance(prev, t) {
				if c.dynamicToolMeta == nil {
					c.dynamicToolMeta = make(map[string]dynamicToolBinding)
				}
				c.dynamicToolMeta[name] = dynamicToolBinding{
					tool: t,
					meta: tool.ToolMetadata{
						Source: tool.SourcePlugin,
						Group:  pluginName,
					},
				}
			}
		}
		for name := range c.dynamicToolMeta {
			if _, ok := req.Tools[name]; !ok {
				delete(c.dynamicToolMeta, name)
			}
		}
		c.mu.Unlock()
	}

	// 2. 通过公共前缀与公共后缀精确比对消息列表变化。
	beforeMsgs := before.msgs
	afterMsgs := req.Messages

	prefix := 0
	for prefix < len(beforeMsgs) && prefix < len(afterMsgs) && msgMatchesSnapshot(afterMsgs[prefix], beforeMsgs[prefix]) {
		prefix++
	}
	suffix := 0
	for suffix < len(beforeMsgs)-prefix && suffix < len(afterMsgs)-prefix &&
		msgMatchesSnapshot(afterMsgs[len(afterMsgs)-1-suffix], beforeMsgs[len(beforeMsgs)-1-suffix]) {
		suffix++
	}

	beforeMid := beforeMsgs[prefix : len(beforeMsgs)-suffix]
	afterMid := afterMsgs[prefix : len(afterMsgs)-suffix]
	if len(beforeMid) == 0 && len(afterMid) == 0 {
		return
	}

	nonSysCat := category
	if pluginName == "" && source == "before_model_callback" {
		nonSysCat = model.ContextCategoryConversation
	}

	// 场景 A：纯新增消息（前插、中插或追加）。
	if len(beforeMid) == 0 {
		for _, m := range afterMid {
			if m.Role == model.RoleSystem {
				c.RecordText(category, source, pluginName, m.Content)
			} else {
				c.RecordMessages(nonSysCat, source, pluginName, []model.Message{m})
			}
		}
		return
	}

	// 场景 B：等长原地修改（支持 System 局部微调/整段替换、非 System 正文或 ContentParts 增量/替换）。
	if len(beforeMid) == len(afterMid) {
		for i := range afterMid {
			bm := beforeMid[i]
			am := afterMid[i]
			if msgMatchesSnapshot(am, bm) {
				continue
			}
			amParts := joinContentPartsText(am.ContentParts)

			if bm.role == model.RoleSystem && am.Role == model.RoleSystem {
				if bm.content != am.Content {
					if strings.Contains(am.Content, bm.content) {
						if added := extractInsertedText(bm.content, am.Content); added != "" {
							c.RecordText(category, source, pluginName, added)
						}
					} else {
						removed, added := diffTextSpan(bm.content, am.Content)
						c.applySystemTextReplacement(removed, req.Messages)
						if added != "" {
							c.RecordText(category, source, pluginName, added)
						}
					}
				}
				if bm.partsText != amParts {
					if added := extractInsertedText(bm.partsText, amParts); added != "" {
						c.RecordText(category, source, pluginName, added)
					}
				}
				continue
			}

			// 非 System 消息被修改：区分纯增量（保留原历史 + 记录子串增量）与替换（撤销旧消息 + 记录新消息）。
			if bm.role == am.Role && bm.toolID == am.ToolID &&
				strings.Contains(am.Content, bm.content) && strings.Contains(amParts, bm.partsText) {
				if am.Content != bm.content {
					if added := extractInsertedText(bm.content, am.Content); added != "" {
						c.RecordMessageDelta(nonSysCat, source, pluginName, am.Role, am.ToolID, added)
					}
				}
				if amParts != bm.partsText {
					if added := extractInsertedText(bm.partsText, amParts); added != "" {
						c.RecordMessageDelta(nonSysCat, source, pluginName, am.Role, am.ToolID, added)
					}
				}
			} else {
				c.pruneRemovedMessage(bm)
				c.RecordMessages(nonSysCat, source, pluginName, []model.Message{am})
			}
		}
		return
	}

	// 场景 C：删除或复杂增删改：先撤销被删除的旧系统/非系统消息记录，再记录新增消息。
	for _, bm := range beforeMid {
		if bm.role != model.RoleSystem {
			c.pruneRemovedMessage(bm)
		}
	}
	c.pruneReplacedSystemEntries(req.Messages)
	for _, m := range afterMid {
		if m.Role == model.RoleSystem {
			c.RecordText(category, source, pluginName, m.Content)
		} else {
			c.RecordMessages(nonSysCat, source, pluginName, []model.Message{m})
		}
	}
}

// applySystemTextReplacement 在系统消息发生局部修改或整段替换时更新既有系统文本条目：
// 若仅局部修改了某段子串（如改掉 401 字指令的最后 1 字），则从原条目中精确扣除 removed 子串，
// 保留其余 400 字归属不变；若整段已不复存在，则移除该条目。
func (c *Collector) applySystemTextReplacement(removed string, messages []model.Message) {
	var sysContents []string
	for i := range messages {
		if messages[i].Role == model.RoleSystem {
			sysContents = append(sysContents, messages[i].Content)
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	kept := c.entries[:0]
	for _, e := range c.entries {
		isSysText := e.kind == entryKindText &&
			!(e.category == model.ContextCategoryConversation && e.source == "session_summary" && e.detail == "user")
		if !isSysText {
			kept = append(kept, e)
			continue
		}
		if textPresentInAny(e.text, sysContents) {
			kept = append(kept, e)
			continue
		}
		if removed != "" && len(removed) < len(e.text) {
			if idx := strings.LastIndex(e.text, removed); idx >= 0 {
				updated := e.text[:idx] + e.text[idx+len(removed):]
				if strings.TrimSpace(updated) != "" {
					e.text = updated
					kept = append(kept, e)
					continue
				}
			}
		}
		// 整段已被替换或删除，丢弃该旧条目。
	}
	c.entries = kept
}

// pruneRemovedMessage 从已记录的非 System 消息条目中撤销被 BeforeModel/Plugin 删除或替换的旧消息。
func (c *Collector) pruneRemovedMessage(removed msgSnapshot) {
	c.mu.Lock()
	defer c.mu.Unlock()
	kept := c.entries[:0]
	removedOnce := false
	for _, e := range c.entries {
		if e.kind == entryKindMessages && !removedOnce {
			filtered := e.messages[:0]
			for _, m := range e.messages {
				if !removedOnce && msgMatchesSnapshot(m, removed) {
					removedOnce = true
					continue
				}
				filtered = append(filtered, m)
			}
			e.messages = filtered
			if len(e.messages) == 0 {
				continue
			}
		}
		kept = append(kept, e)
	}
	c.entries = kept
}

// pruneReplacedSystemEntries 移除已被回调替换或删除、不再出现在当前系统消息中的旧文本记录。
func (c *Collector) pruneReplacedSystemEntries(messages []model.Message) {
	var sysContents []string
	for i := range messages {
		if messages[i].Role == model.RoleSystem {
			sysContents = append(sysContents, messages[i].Content)
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	kept := c.entries[:0]
	for _, e := range c.entries {
		if e.kind == entryKindText && !(e.category == model.ContextCategoryConversation && e.source == "session_summary" && e.detail == "user") {
			if !textPresentInAny(e.text, sysContents) {
				continue
			}
		}
		kept = append(kept, e)
	}
	c.entries = kept
}

func textPresentInAny(text string, corpus []string) bool {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return false
	}
	for _, c := range corpus {
		if strings.Contains(c, text) || strings.Contains(c, trimmed) {
			return true
		}
	}
	return false
}

// diffTextSpan 按完整 UTF-8 rune 边界返回 (removed, added) 差异区间。
func diffTextSpan(before, after string) (string, string) {
	if before == after {
		return "", ""
	}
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
	removed := before[prefixBytes : len(before)-suffixBytes]
	added := after[prefixBytes : len(after)-suffixBytes]
	return removed, strings.TrimSpace(added)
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
	_, added := diffTextSpan(before, after)
	return added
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

	if inv != nil {
		c.inv = inv
	}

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
	c.nonSysTracked = c.nonSysTracked[:0]
	c.sysTracked = c.sysTracked[:0]

	for _, e := range c.entries {
		var tokens int
		switch e.kind {
		case entryKindText:
			isUserSummary := e.category == model.ContextCategoryConversation &&
				e.source == "session_summary" && e.detail == "user"
			t, err := counter.CountTokens(ctx, model.Message{
				Role:    model.RoleSystem,
				Content: e.text,
			})
			if err == nil {
				tokens = t
			}
			if tokens > 0 && isUserSummary {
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
				if tokens > 0 {
					isHistory := e.category == model.ContextCategoryConversation && e.source == "history"
					for _, m := range e.messages {
						mt, merr := counter.CountTokens(ctx, m)
						if merr != nil || mt <= 0 {
							continue
						}
						if m.Role == model.RoleSystem {
							// 记录以 RoleSystem 形态注入的消息分段（如 injected_context 中的系统消息），
							// 确保裁剪保留系统消息时不会丢失该分段。
							c.sysTracked = append(c.sysTracked, trackedSysMessage{
								category: e.category,
								source:   e.source,
								detail:   e.detail,
								content:  m.Content,
								tokens:   mt,
							})
							continue
						}
						if !isHistory {
							c.nonSysTracked = append(c.nonSysTracked, trackedNonSysMessage{
								category:  e.category,
								source:    e.source,
								detail:    e.detail,
								role:      m.Role,
								content:   m.Content,
								partsText: joinContentPartsText(m.ContentParts),
								toolID:    m.ToolID,
								tokens:    mt,
								isDelta:   false,
							})
						}
					}
				}
			}
		case entryKindMessageDelta:
			t, err := counter.CountTokens(ctx, model.Message{
				Role:    e.role,
				Content: e.text,
			})
			if err == nil {
				tokens = t
			}
			if tokens > 0 {
				c.nonSysTracked = append(c.nonSysTracked, trackedNonSysMessage{
					category: e.category,
					source:   e.source,
					detail:   e.detail,
					role:     e.role,
					content:  e.text,
					toolID:   e.toolID,
					tokens:   tokens,
					isDelta:  true,
				})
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

	// 按优先级解析工具来源元数据并统计 req.Tools 的 JSON Schema Token 占用。
	if len(req.Tools) > 0 {
		segments = c.appendToolSegments(ctx, inv, counter, req.Tools, segments)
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
// 1. 若 failover 等包装模型上报了实际候选模型与请求快照，采用最内层实际候选模型的窗口上限与消息；
// 2. 通过内容哈希指纹检测模型适配器内部是否触发了 EnableTokenTailoring 裁剪，并在必要时精确重算留存分段；
// 3. 结合模型真实返回的 Usage.PromptTokens 执行对齐校准。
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

	// 若 failover 切换到了实际候选模型，无条件按实际候选模型重新解析 ModelName 与 ContextWindow
	// （未知窗口的私有备用模型清空为 0，不继承失败主模型的旧窗口；Run 显式窗口仍保持最高优先级）。
	if c.actualModel != nil {
		usage.ModelName = c.actualModel.Info().Name
		usage.ContextWindow = resolveContextWindow(c.inv, c.actualModel)
	}

	// 优先使用 failover 上报的实际请求快照（避免并发改写调用方原始 req），否则使用外层 req。
	effectiveReq := c.actualRequest
	if effectiveReq == nil {
		effectiveReq = req
	}

	// 通过全量消息内容 FNV-1a 哈希检测模型适配器是否在 GenerateContent 内部修改了消息序列。
	if effectiveReq != nil {
		afterFP := computeFingerprint(effectiveReq.Messages)
		if afterFP != c.fingerprint {
			usage.Tailored = true
			c.recomputeTailoredConversation(ctx, usage, effectiveReq.Messages)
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

	// 分离留存的 system 与非 system 消息。
	nonSys := make([]model.Message, 0, len(messages))
	var survivingSysContents []string
	survivingToolMsgs := make(map[string]string)
	var survivingUserContents []string
	var survivingToolContents []string
	for _, msg := range messages {
		if msg.Role == model.RoleSystem {
			survivingSysContents = append(survivingSysContents, msg.Content)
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

	type segKey struct {
		cat    model.ContextCategory
		source string
		detail string
	}

	// 1. 核对 tool-result 注入的 Skill 正文留存情况。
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

	// 2. 核对所有非 history 的非 system 消息分段：
	//    - isDelta == true（追加到既有消息的多个插件子串）允许多个插件同时匹配同一条留存宿主消息；
	//    - isDelta == false（完整消息）按单条消息匹配，避免重复匹配同一消息。
	nonSysTrackedTotals := make(map[segKey]int, len(c.nonSysTracked))
	survivingNonSysTracked := make(map[segKey]int, len(c.nonSysTracked))
	survivingNonSysTrackedTokens := 0
	usedWholeNonSysIdx := make([]bool, len(nonSys))
	for _, tracked := range c.nonSysTracked {
		k := segKey{cat: tracked.category, source: tracked.source, detail: tracked.detail}
		nonSysTrackedTotals[k] += tracked.tokens

		if tracked.isDelta {
			for _, m := range nonSys {
				if m.Role != tracked.role || m.ToolID != tracked.toolID {
					continue
				}
				if strings.Contains(m.Content, tracked.content) ||
					strings.Contains(joinContentPartsText(m.ContentParts), tracked.content) {
					survivingNonSysTracked[k] += tracked.tokens
					survivingNonSysTrackedTokens += tracked.tokens
					break
				}
			}
			continue
		}

		for idx, m := range nonSys {
			if usedWholeNonSysIdx[idx] {
				continue
			}
			mParts := joinContentPartsText(m.ContentParts)
			if m.Role == tracked.role && m.ToolID == tracked.toolID &&
				(m.Content == tracked.content || (tracked.content != "" && strings.Contains(m.Content, tracked.content))) &&
				(tracked.partsText == "" || strings.Contains(mParts, tracked.partsText)) {
				usedWholeNonSysIdx[idx] = true
				survivingNonSysTracked[k] += tracked.tokens
				survivingNonSysTrackedTokens += tracked.tokens
				break
			}
		}
	}

	// 3. 核对以 RoleSystem 形态注入的 conversation 分段（如 injected_context 中的系统消息）留存情况。
	survivingSysTracked := make(map[segKey]int, len(c.sysTracked))
	for _, st := range c.sysTracked {
		if textPresentInAny(st.content, survivingSysContents) {
			k := segKey{cat: st.category, source: st.source, detail: st.detail}
			survivingSysTracked[k] += st.tokens
		}
	}

	// 4. 核对用户模式注入的 session_summary 是否仍留存在裁剪后的用户消息中。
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
			// 保留位于系统消息中的记忆、召回及 system 模式摘要；
			// 其余 conversation 分段由下方的留存核对结果统一重建。
			if seg.Source == "preload_memory" ||
				seg.Source == "preload_session_recall" ||
				(seg.Source == "session_summary" && seg.Detail != "user") {
				kept = append(kept, seg)
			}
			continue
		}
		k := segKey{cat: seg.Category, source: seg.Source, detail: seg.Detail}
		if origInj, ok := injectedTotals[k]; ok {
			if dropped := origInj - survivingInjected[k]; dropped > 0 {
				seg.EstimatedTokens -= dropped
			}
		}
		if origTracked, ok := nonSysTrackedTotals[k]; ok {
			if dropped := origTracked - survivingNonSysTracked[k]; dropped > 0 {
				seg.EstimatedTokens -= dropped
			}
		}
		if seg.EstimatedTokens <= 0 {
			continue
		}
		kept = append(kept, seg)
	}

	// 补回留存的 conversation 类系统注入消息（如 injected_context 中的 RoleSystem 消息）。
	for k, tokens := range survivingSysTracked {
		if k.cat == model.ContextCategoryConversation && tokens > 0 {
			kept = append(kept, model.ContextSegment{
				Category:        k.cat,
				Source:          k.source,
				Detail:          k.detail,
				EstimatedTokens: tokens,
			})
		}
	}

	// 补回留存的 conversation 类非 history 分段（例如 surviving few_shot / injected_context / before_model_callback）。
	for k, tokens := range survivingNonSysTracked {
		if k.cat == model.ContextCategoryConversation && tokens > 0 {
			kept = append(kept, model.ContextSegment{
				Category:        k.cat,
				Source:          k.source,
				Detail:          k.detail,
				EstimatedTokens: tokens,
			})
		}
	}

	if survivingUserSummaryTokens > 0 {
		kept = append(kept, model.ContextSegment{
			Category:        model.ContextCategoryConversation,
			Source:          "session_summary",
			Detail:          "user",
			EstimatedTokens: survivingUserSummaryTokens,
		})
	}

	// 从非 system 消息总 Token 中扣除已单独归因的所有留存分段，剩余部分归入 history，确保零重复计数。
	historyTokens := tailoredTokens - survivingInjectTokens - survivingNonSysTrackedTokens - survivingUserSummaryTokens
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

func (c *Collector) appendToolSegments(
	ctx context.Context,
	inv *agent.Invocation,
	counter model.TokenCounter,
	tools map[string]tool.Tool,
	segments []model.ContextSegment,
) []model.ContextSegment {
	var extResolver extensionToolMetadataResolver
	if inv != nil && inv.Agent != nil {
		if r, ok := inv.Agent.(extensionToolMetadataResolver); ok {
			extResolver = r
		}
	}
	var externalNames map[string]bool
	if inv != nil {
		externalNames = inv.RunOptions.ExternalToolNames
	}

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
		// 来源解析优先级（均按工具实例精确匹配，避免同名冲突）：
		// 显式工具元数据 > 插件动态新增/替换 > 扩展注册实例 > 外部工具 > 默认 function_tools。
		meta := tool.MetadataOf(t)
		if meta.Source == "" {
			if dyn, ok := c.dynamicToolMeta[name]; ok && sameToolInstance(dyn.tool, t) {
				meta = dyn.meta
			} else if extResolver != nil {
				if extMeta, ok := extResolver.ResolveExtensionToolMetadata(t); ok {
					meta = extMeta
				}
			}
			if meta.Source == "" && externalNames[name] {
				meta = tool.ToolMetadata{Source: tool.SourceExternal}
			}
		}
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
