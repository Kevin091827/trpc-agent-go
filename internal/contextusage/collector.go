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

// textSpan 表示某条宿主消息中的一段归属明确的文本或完整消息贡献。
type textSpan struct {
	category model.ContextCategory
	source   string
	detail   string
	role     model.Role
	text     string
	msg      *model.Message
}

// msgSlot 与 req.Messages 中的单条消息一一对应，保存该宿主消息的快照及其所有来源分段。
type msgSlot struct {
	snap  msgSnapshot
	spans []textSpan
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
	mu               sync.Mutex
	cfg              agent.ContextUsageConfig
	inv              *agent.Invocation
	callIndex        int
	entries          []rawEntry
	slotsBound       bool
	slots            []msgSlot
	beforeSlots      []msgSlot
	dynamicToolMeta  map[string]dynamicToolBinding
	beforeSnap       *model.ContextWindowUsage
	fingerprint      uint64
	actualModel      model.Model
	actualMessages   []model.Message
	observedMessages []model.Message
	finalized        bool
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

// SetActualCall 记录实际成功响应的候选模型及其不可变消息快照（用于 failover / hedge 等包装模型）。
// 采用首次写入优先（first-write-wins），并在上报当下深拷贝消息切片防止后续 defer 改写。
func (c *Collector) SetActualCall(m model.Model, req *model.Request) {
	if c == nil || m == nil {
		return
	}
	var copied []model.Message
	if req != nil {
		copied = cloneMessagesShallow(req.Messages)
	}
	c.mu.Lock()
	if c.actualModel == nil {
		c.actualModel = m
		c.actualMessages = copied
	}
	c.mu.Unlock()
}

// CaptureObservedMessages 在收到候选响应当下保存不可变消息快照，
// 避免自定义 IterModel 在流结束后通过 defer 恢复 req.Messages 导致裁剪检测失效。
func (c *Collector) CaptureObservedMessages(messages []model.Message) {
	if c == nil || len(messages) == 0 {
		return
	}
	copied := cloneMessagesShallow(messages)
	c.mu.Lock()
	c.observedMessages = copied
	c.mu.Unlock()
}

func cloneMessagesShallow(src []model.Message) []model.Message {
	if len(src) == 0 {
		return nil
	}
	dst := make([]model.Message, len(src))
	for i := range src {
		dst[i] = src[i]
		if len(src[i].ContentParts) > 0 {
			parts := make([]model.ContentPart, len(src[i].ContentParts))
			for j := range src[i].ContentParts {
				parts[j] = src[i].ContentParts[j]
				if src[i].ContentParts[j].Text != nil {
					t := *src[i].ContentParts[j].Text
					parts[j].Text = &t
				}
			}
			dst[i].ContentParts = parts
		}
		if len(src[i].ToolCalls) > 0 {
			tcs := make([]model.ToolCall, len(src[i].ToolCalls))
			copy(tcs, src[i].ToolCalls)
			dst[i].ToolCalls = tcs
		}
	}
	return dst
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
	c.slotsBound = false
	c.slots = nil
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

func snapshotOfMessage(m model.Message) msgSnapshot {
	return msgSnapshot{
		role:      m.Role,
		content:   m.Content,
		partsText: joinContentPartsText(m.ContentParts),
		toolID:    m.ToolID,
	}
}

// RequestSnapshot 记录 BeforeModel 插件或回调执行前的轻量请求快照，用于精确计算增删改差量。
type RequestSnapshot struct {
	msgs    []msgSnapshot
	rawMsgs []model.Message
	tools   map[string]tool.Tool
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
		msgs:    make([]msgSnapshot, len(req.Messages)),
		rawMsgs: cloneMessagesShallow(req.Messages),
	}
	for i := range req.Messages {
		snap.msgs[i] = snapshotOfMessage(req.Messages[i])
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

// sameToolInstance 安全比较两个工具实例是否相同，使用 reflect.Value.Comparable() 防止动态 map/slice 触发 panic。
func sameToolInstance(a, b tool.Tool) bool {
	if a == nil || b == nil {
		return a == b
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if !va.IsValid() || !vb.IsValid() || va.Type() != vb.Type() {
		return false
	}
	if va.Kind() == reflect.Pointer {
		return va.Pointer() == vb.Pointer()
	}
	if va.Comparable() && vb.Comparable() {
		return va.Equal(vb)
	}
	return reflect.DeepEqual(a, b)
}

// bindPreprocessSlotsLocked 将 preprocess 阶段记录的 entries 绑定到具体的每条消息槽位（1 对 1 映射）。
func (c *Collector) bindPreprocessSlotsLocked(messages []model.Message) {
	if c.slotsBound {
		return
	}
	slots := make([]msgSlot, len(messages))
	for i, m := range messages {
		slots[i] = msgSlot{snap: snapshotOfMessage(m)}
	}

	if len(c.entries) == 0 {
		// 兜底：未经标准 Processor 埋点时，按角色归入各消息槽位。
		for i, m := range messages {
			cat := model.ContextCategoryConversation
			src := "history"
			if m.Role == model.RoleSystem {
				cat = model.ContextCategorySystemPrompt
				src = "system_message"
			}
			mc := m
			slots[i].spans = append(slots[i].spans, textSpan{
				category: cat,
				source:   src,
				role:     m.Role,
				msg:      &mc,
			})
		}
		c.slots = slots
		c.slotsBound = true
		return
	}

	// 按顺序将各类 preprocess entry 精确挂载到宿主槽位。
	usedMsgSlot := make([]bool, len(slots))
	for _, e := range c.entries {
		switch e.kind {
		case entryKindText:
			isUserSummary := e.category == model.ContextCategoryConversation &&
				e.source == "session_summary" && e.detail == "user"
			span := textSpan{
				category: e.category,
				source:   e.source,
				detail:   e.detail,
				role:     model.RoleSystem,
				text:     e.text,
			}
			if isUserSummary {
				span.role = model.RoleUser
			}
			bound := false
			for i := range slots {
				if isUserSummary {
					if slots[i].snap.role == model.RoleUser && containsText(slots[i].snap.content, e.text) {
						slots[i].spans = append(slots[i].spans, span)
						bound = true
						break
					}
				} else {
					if slots[i].snap.role == model.RoleSystem && containsText(slots[i].snap.content, e.text) {
						slots[i].spans = append(slots[i].spans, span)
						bound = true
						break
					}
				}
			}
			if !bound && len(slots) > 0 {
				// 兜底挂载到首个匹配角色的槽位（或槽位 0）。
				for i := range slots {
					if slots[i].snap.role == span.role {
						slots[i].spans = append(slots[i].spans, span)
						bound = true
						break
					}
				}
				if !bound {
					slots[0].spans = append(slots[0].spans, span)
				}
			}

		case entryKindToolResultInjection:
			span := textSpan{
				category: e.category,
				source:   e.source,
				detail:   e.detail,
				role:     model.RoleTool,
				text:     e.text,
			}
			bound := false
			if e.toolID != "" {
				for i := range slots {
					if slots[i].snap.role == model.RoleTool && slots[i].snap.toolID == e.toolID {
						slots[i].spans = append(slots[i].spans, span)
						bound = true
						break
					}
				}
			}
			if !bound {
				for i := range slots {
					if slots[i].snap.role == model.RoleTool && containsText(slots[i].snap.content, e.text) {
						slots[i].spans = append(slots[i].spans, span)
						bound = true
						break
					}
				}
			}

		case entryKindMessages:
			for _, m := range e.messages {
				mc := m
				span := textSpan{
					category: e.category,
					source:   e.source,
					detail:   e.detail,
					role:     m.Role,
					msg:      &mc,
				}
				// 优先精确匹配未被占用的同角色同内容槽位；其次匹配被摘要/Skill 拼接后的宿主槽位。
				idx := findHostSlotForMessage(slots, usedMsgSlot, m)
				if idx >= 0 {
					usedMsgSlot[idx] = true
					slots[idx].spans = append(slots[idx].spans, span)
				}
			}
		}
	}

	c.slots = slots
	c.slotsBound = true
}

func findHostSlotForMessage(slots []msgSlot, used []bool, m model.Message) int {
	mParts := joinContentPartsText(m.ContentParts)
	// 第一轮：精确匹配（角色、ToolID、Content、ContentParts 完全一致）。
	for i := range slots {
		if used[i] {
			continue
		}
		if slots[i].snap.role == m.Role &&
			slots[i].snap.toolID == m.ToolID &&
			slots[i].snap.content == m.Content &&
			slots[i].snap.partsText == mParts {
			return i
		}
	}
	// 第二轮：宿主内容包含原消息内容（例如用户消息前拼接了 user 模式摘要，或 tool 消息后拼接了 Skill 正文）。
	for i := range slots {
		if used[i] {
			continue
		}
		if slots[i].snap.role == m.Role &&
			slots[i].snap.toolID == m.ToolID &&
			(m.Content == "" || strings.Contains(slots[i].snap.content, m.Content)) {
			return i
		}
	}
	return -1
}

func containsText(haystack, needle string) bool {
	if needle == "" {
		return false
	}
	if strings.Contains(haystack, needle) {
		return true
	}
	trimmed := strings.TrimSpace(needle)
	return trimmed != "" && strings.Contains(haystack, trimmed)
}

// RecordPluginDelta 根据前后快照对比，在 1 对 1 的 msgSlot 视图上精确更新每条宿主消息的增删改归因。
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

	c.mu.Lock()
	defer c.mu.Unlock()

	// 确保 preprocess 阶段的 entries 已绑定到 before.rawMsgs 对应的槽位。
	if !c.slotsBound {
		c.bindPreprocessSlotsLocked(before.rawMsgs)
	}

	// 1. 追踪插件动态新增或替换的工具（使用安全实例比较，防止动态 map 触发 panic）。
	if pluginName != "" {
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
	}

	// 若 slots 长度与 before.msgs 不一致（防御性对齐），按当前 before 重新对齐。
	beforeMsgs := before.msgs
	afterMsgs := req.Messages
	if len(c.slots) != len(beforeMsgs) {
		c.slotsBound = false
		c.bindPreprocessSlotsLocked(before.rawMsgs)
	}

	// 2. 公共前缀与公共后缀精确比对。
	prefix := 0
	for prefix < len(beforeMsgs) && prefix < len(afterMsgs) && msgMatchesSnapshot(afterMsgs[prefix], beforeMsgs[prefix]) {
		prefix++
	}
	suffix := 0
	for suffix < len(beforeMsgs)-prefix && suffix < len(afterMsgs)-prefix &&
		msgMatchesSnapshot(afterMsgs[len(afterMsgs)-1-suffix], beforeMsgs[len(beforeMsgs)-1-suffix]) {
		suffix++
	}

	beforeSlotsMid := c.slots[prefix : len(c.slots)-suffix]
	beforeMsgsMid := beforeMsgs[prefix : len(beforeMsgs)-suffix]
	afterMsgsMid := afterMsgs[prefix : len(afterMsgs)-suffix]
	if len(beforeMsgsMid) == 0 && len(afterMsgsMid) == 0 {
		return
	}

	catForRole := func(r model.Role) model.ContextCategory {
		if r != model.RoleSystem && pluginName == "" && source == "before_model_callback" {
			return model.ContextCategoryConversation
		}
		return category
	}

	// 3. 在中间差异区间内，按同角色顺序配对原地修改的槽位；多余的旧槽位视为删除，多余的新消息视为新增。
	paired := 0
	for paired < len(beforeMsgsMid) && paired < len(afterMsgsMid) &&
		beforeMsgsMid[paired].role == afterMsgsMid[paired].Role &&
		beforeMsgsMid[paired].toolID == afterMsgsMid[paired].ToolID {
		paired++
	}

	newMidSlots := make([]msgSlot, 0, len(afterMsgsMid))
	for i := 0; i < paired; i++ {
		slot := cloneSlot(beforeSlotsMid[i])
		bm := beforeMsgsMid[i]
		am := afterMsgsMid[i]
		slot.snap = snapshotOfMessage(am)
		amParts := joinContentPartsText(am.ContentParts)
		editCat := catForRole(am.Role)

		// 处理 Content 变化（支持追加、前置、正中插入、局部修改、整段替换）。
		if bm.content != am.Content {
			removed, added := diffTextSpan(bm.content, am.Content)
			switch {
			case removed == "":
				// 纯新增（追加、前置或正中插入）：完整保留既有全部 spans，仅追加新增片段。
				if added != "" {
					slot.spans = append(slot.spans, textSpan{
						category: editCat,
						source:   source,
						detail:   pluginName,
						role:     am.Role,
						text:     added,
					})
				}
			case removed == bm.content:
				// 整条正文被完全替换：撤销该宿主上的所有旧 spans，仅保留新内容归属。
				slot.spans = nil
				if am.Content != "" {
					slot.spans = append(slot.spans, textSpan{
						category: editCat,
						source:   source,
						detail:   pluginName,
						role:     am.Role,
						text:     am.Content,
					})
				}
			default:
				// 局部修改：从受影响的旧 span 中扣除 removed，再追加 added。
				applyRemovedToSlotSpans(&slot, removed)
				if added != "" {
					slot.spans = append(slot.spans, textSpan{
						category: editCat,
						source:   source,
						detail:   pluginName,
						role:     am.Role,
						text:     added,
					})
				}
			}
		}

		// 处理 ContentParts 文本变化。
		if bm.partsText != amParts {
			removedP, addedP := diffTextSpan(bm.partsText, amParts)
			if removedP != "" {
				applyRemovedToSlotSpans(&slot, removedP)
			}
			if addedP != "" {
				slot.spans = append(slot.spans, textSpan{
					category: editCat,
					source:   source,
					detail:   pluginName,
					role:     am.Role,
					text:     addedP,
				})
			}
		}
		newMidSlots = append(newMidSlots, slot)
	}

	// 新增的未配对消息 -> 创建独立新槽位。
	for i := paired; i < len(afterMsgsMid); i++ {
		am := afterMsgsMid[i]
		mc := am
		newMidSlots = append(newMidSlots, msgSlot{
			snap: snapshotOfMessage(am),
			spans: []textSpan{{
				category: catForRole(am.Role),
				source:   source,
				detail:   pluginName,
				role:     am.Role,
				msg:      &mc,
			}},
		})
	}

	// 重组完整 slots（被删除的 beforeSlotsMid[paired:] 及其所有 spans 自动撤销）。
	updated := make([]msgSlot, 0, prefix+len(newMidSlots)+suffix)
	updated = append(updated, c.slots[:prefix]...)
	updated = append(updated, newMidSlots...)
	updated = append(updated, c.slots[len(c.slots)-suffix:]...)
	c.slots = updated
}

func applyRemovedToSlotSpans(slot *msgSlot, removed string) {
	if slot == nil || removed == "" {
		return
	}
	kept := slot.spans[:0]
	deducted := false
	for _, sp := range slot.spans {
		if !deducted {
			if sp.msg != nil && strings.Contains(sp.msg.Content, removed) {
				mc := *sp.msg
				idx := strings.LastIndex(mc.Content, removed)
				mc.Content = mc.Content[:idx] + mc.Content[idx+len(removed):]
				sp.msg = &mc
				deducted = true
			} else if sp.text != "" && strings.Contains(sp.text, removed) {
				idx := strings.LastIndex(sp.text, removed)
				sp.text = sp.text[:idx] + sp.text[idx+len(removed):]
				deducted = true
				if strings.TrimSpace(sp.text) == "" {
					continue
				}
			}
		}
		kept = append(kept, sp)
	}
	slot.spans = kept
}

func cloneSlot(s msgSlot) msgSlot {
	cp := msgSlot{snap: s.snap}
	if len(s.spans) > 0 {
		cp.spans = make([]textSpan, len(s.spans))
		copy(cp.spans, s.spans)
	}
	return cp
}

func cloneSlots(src []msgSlot) []msgSlot {
	if len(src) == 0 {
		return nil
	}
	dst := make([]msgSlot, len(src))
	for i := range src {
		dst[i] = cloneSlot(src[i])
	}
	return dst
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

func countSlotSpans(ctx context.Context, counter model.TokenCounter, slots []msgSlot) []model.ContextSegment {
	segments := make([]model.ContextSegment, 0, len(slots)*2)
	for _, slot := range slots {
		for _, sp := range slot.spans {
			var tokens int
			if sp.msg != nil {
				if t, err := counter.CountTokens(ctx, *sp.msg); err == nil {
					tokens = t
				}
			} else if sp.text != "" {
				if t, err := counter.CountTokens(ctx, model.Message{
					Role:    sp.role,
					Content: sp.text,
				}); err == nil {
					tokens = t
				}
			}
			if tokens <= 0 {
				continue
			}
			segments = append(segments, model.ContextSegment{
				Category:        sp.category,
				Source:          sp.source,
				Detail:          sp.detail,
				EstimatedTokens: tokens,
			})
		}
	}
	return segments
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

	if !c.slotsBound {
		c.bindPreprocessSlotsLocked(req.Messages)
	}

	contextWindow := resolveContextWindow(inv, callModel)
	modelName := ""
	if callModel != nil {
		modelName = callModel.Info().Name
	}

	segments := countSlotSpans(ctx, counter, c.slots)

	// 按优先级解析工具来源元数据并统计 req.Tools 的 JSON Schema Token 占用。
	if len(req.Tools) > 0 {
		segments = c.appendToolSegments(ctx, inv, counter, req.Tools, segments)
	}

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
	c.beforeSlots = cloneSlots(c.slots)
	c.fingerprint = computeFingerprint(req.Messages)
	return usage
}

// FinalizeAfterModel 在收到模型响应后完成最终快照构建：
// 1. 若 failover / hedge 上报了实际获胜候选模型与不可变请求快照，采用该候选模型的窗口上限与消息；
// 2. 通过内容哈希指纹检测模型适配器内部是否触发了 EnableTokenTailoring 裁剪，并按留存槽位精确重建分段；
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

	// 若 failover/hedge 切换到了实际候选模型，无条件按实际候选模型重新解析 ModelName 与 ContextWindow
	// （未知窗口的私有备用模型清空为 0，不继承失败主模型的旧窗口；Run 显式窗口仍保持最高优先级）。
	if c.actualModel != nil {
		usage.ModelName = c.actualModel.Info().Name
		usage.ContextWindow = resolveContextWindow(c.inv, c.actualModel)
	}

	// 优先使用不可变消息快照（actualMessages > observedMessages > req.Messages）。
	var effectiveMsgs []model.Message
	switch {
	case c.actualMessages != nil:
		effectiveMsgs = c.actualMessages
	case c.observedMessages != nil:
		effectiveMsgs = c.observedMessages
	case req != nil:
		effectiveMsgs = req.Messages
	}

	if effectiveMsgs != nil {
		afterFP := computeFingerprint(effectiveMsgs)
		if afterFP != c.fingerprint {
			usage.Tailored = true
			c.recomputeTailoredFromSlots(ctx, usage, effectiveMsgs)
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

// recomputeTailoredFromSlots 将裁剪后实际留存的消息与 beforeSlots 按 1 对 1 顺序匹配：
// - 被裁掉的整条消息槽位（含其上附带的插件后缀、独立 skills_loaded 系统消息等）自动剔除；
// - 留存的宿主消息槽位完整保留其上所有来源分段，绝不重复匹配其他轮次的相同后缀；
// - 工具定义分段保持不变。
func (c *Collector) recomputeTailoredFromSlots(
	ctx context.Context,
	usage *model.ContextWindowUsage,
	surviving []model.Message,
) {
	counter := c.cfg.TokenCounter
	if counter == nil {
		counter = model.NewSimpleTokenCounter()
	}

	usedSlot := make([]bool, len(c.beforeSlots))
	survivingSlots := make([]msgSlot, 0, len(surviving))
	for _, m := range surviving {
		matched := -1
		for idx := range c.beforeSlots {
			if usedSlot[idx] {
				continue
			}
			if msgMatchesSnapshot(m, c.beforeSlots[idx].snap) {
				matched = idx
				break
			}
		}
		if matched >= 0 {
			usedSlot[matched] = true
			survivingSlots = append(survivingSlots, c.beforeSlots[matched])
			continue
		}
		// 若自定义裁剪策略改写了单条消息正文，按留存消息兜底归因。
		mc := m
		cat := model.ContextCategoryConversation
		src := "history"
		detail := "tailored"
		if m.Role == model.RoleSystem {
			cat = model.ContextCategorySystemPrompt
			src = "system_message"
			detail = ""
		}
		survivingSlots = append(survivingSlots, msgSlot{
			snap: snapshotOfMessage(m),
			spans: []textSpan{{
				category: cat,
				source:   src,
				detail:   detail,
				role:     m.Role,
				msg:      &mc,
			}},
		})
	}

	rebuilt := countSlotSpans(ctx, counter, survivingSlots)

	// 保留原有工具定义类分段（Token Tailoring 不裁剪 req.Tools）。
	for _, seg := range usage.Segments {
		if isToolSegmentSource(seg.Source) {
			rebuilt = append(rebuilt, seg)
		}
	}
	usage.Segments = mergeSegments(rebuilt)
}

func isToolSegmentSource(source string) bool {
	switch source {
	case "function_tools", "knowledge_tools", "workspace_tools", "external_tools",
		"mcp_tools", "skill_tools", "plugin_tools", "subagent_tools":
		return true
	default:
		return false
	}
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
		// 来源解析优先级（按工具实例安全匹配，避免同名冲突及动态 map panic）：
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
