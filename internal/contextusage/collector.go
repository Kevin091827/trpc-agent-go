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
	"math"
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

const stateKeySelectedExtensionToolMeta = "internal:contextusage:selected_extension_tool_meta"

type entryKind int

const (
	entryKindText entryKind = iota
	entryKindMessages
	entryKindToolResultInjection
	entryKindToolResultReplacement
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

// provenanceTag 标识某段文本、内容块或工具调用的归属来源。
type provenanceTag struct {
	category model.ContextCategory
	source   string
	detail   string
}

// textSpanInterval 表示字符串字段内一段按字节顺序排列的归属区间 [start, end)。
// 约定：切片按 start 严格递增、互不重叠，且覆盖整个非空字符串。
type textSpanInterval struct {
	tag   provenanceTag
	start int
	end   int
}

// partAttribution 记录单条 ContentPart 的来源归属（文本块细化到字节区间）。
type partAttribution struct {
	tag   provenanceTag
	spans []textSpanInterval
}

// toolCallAttribution 记录单条 ToolCall 的来源归属（参数支持按字节区间细分）。
type toolCallAttribution struct {
	metaTag  provenanceTag
	argSpans []textSpanInterval
}

// msgSlot 与 req.Messages 中的单条消息严格 1 对 1 对应，保存完整消息快照及四个可计数字段的来源归属：
// Content、ReasoningContent、ContentParts 与 ToolCalls。
type msgSlot struct {
	msg            model.Message
	msgHash        uint64
	defaultTag     provenanceTag
	contentSpans   []textSpanInterval
	reasoningSpans []textSpanInterval
	partAttrs      []partAttribution
	toolCallAttrs  []toolCallAttribution
}

// Collector 用于在单次 LLM 调用步骤内收集各阶段的上下文增量贡献并生成最终统计快照。
type Collector struct {
	mu                 sync.Mutex
	cfg                agent.ContextUsageConfig
	inv                *agent.Invocation
	callIndex          int
	entries            []rawEntry
	slotsBound         bool
	slots              []msgSlot
	beforeSlots        []msgSlot
	dynamicToolMeta    map[string]tool.ToolMetadata
	clearedToolOrigins map[string]bool
	beforeSnap         *model.ContextWindowUsage
	fingerprint        uint64
	actualModel        model.Model
	actualMessages     []model.Message
	observedMessages   []model.Message
	finalized          bool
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

// SetSelectedExtensionToolMetadata 在去重选定扩展工具时把最终胜出的扩展工具来源绑定到 Invocation 上，
// 避免在统计阶段通过反射递归比较工具内部状态。
func SetSelectedExtensionToolMetadata(inv *agent.Invocation, origins map[string]tool.ToolMetadata) {
	if inv == nil {
		return
	}
	inv.SetState(stateKeySelectedExtensionToolMeta, origins)
}

// SelectedExtensionToolMetadata 读取当前 Invocation 上在去重阶段绑定的扩展工具来源表。
func SelectedExtensionToolMetadata(inv *agent.Invocation) map[string]tool.ToolMetadata {
	if inv == nil {
		return nil
	}
	origins, ok := agent.GetStateValue[map[string]tool.ToolMetadata](inv, stateKeySelectedExtensionToolMeta)
	if !ok {
		return nil
	}
	return origins
}

// Config 返回当前 Collector 生效的 ContextUsageConfig。
func (c *Collector) Config() agent.ContextUsageConfig {
	if c == nil {
		return agent.ContextUsageConfig{}
	}
	return c.cfg
}

// SetActualCall 记录实际成功响应的候选模型及其不可变消息快照（用于 failover / hedge 等包装模型）。
// 采用首次写入优先（first-write-wins），并在上报当下深拷贝消息切片防止后续改写。
func (c *Collector) SetActualCall(m model.Model, req *model.Request) {
	if c == nil || m == nil {
		return
	}
	var copied []model.Message
	if req != nil {
		copied = model.CloneMessagesSnapshot(req.Messages)
	}
	c.mu.Lock()
	if c.actualModel == nil {
		c.actualModel = m
		c.actualMessages = copied
	}
	c.mu.Unlock()
}

// CaptureObservedMessages 在收到首个有效模型响应分片当下保存不可变消息快照，
// 避免自定义 IterModel 在流结束后通过 defer 恢复 req.Messages 导致裁剪检测失效。
func (c *Collector) CaptureObservedMessages(messages []model.Message) {
	if c == nil || messages == nil {
		return
	}
	copied := model.CloneMessagesSnapshot(messages)
	c.mu.Lock()
	c.observedMessages = copied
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
	c.slotsBound = false
	c.slots = nil
}

// RecordText 记录一段注入到提示词中的文本内容（通常合并写入 RoleSystem 或用户摘要消息）。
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
	copied := model.CloneMessagesSnapshot(msgs)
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

// RecordToolResultInjection 记录追加到既有工具返回消息中的增量文本（例如 SkillsLoadedContentInToolResults 追加模式）。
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

// RecordToolResultReplacement 记录整体替换既有工具返回短结果（如 "loaded: <name>"）的完整正文。
func (c *Collector) RecordToolResultReplacement(
	cat model.ContextCategory,
	source string,
	detail string,
	toolID string,
	fullText string,
) {
	if c == nil || fullText == "" {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = append(c.entries, rawEntry{
		kind:     entryKindToolResultReplacement,
		category: cat,
		source:   source,
		detail:   detail,
		toolID:   toolID,
		text:     fullText,
	})
}

// RequestSnapshot 记录 BeforeModel 插件或回调执行前的不可变请求快照，用于精确计算增删改差量。
type RequestSnapshot struct {
	rawMsgs []model.Message
	hashes  []uint64
	tools   map[string]tool.Tool
}

// SnapshotRequest 在插件或 BeforeModel 回调执行前采集不可变请求快照（含全量可计数字段与工具引用）。
func SnapshotRequest(req *model.Request) RequestSnapshot {
	if req == nil {
		return RequestSnapshot{}
	}
	raw := model.CloneMessagesSnapshot(req.Messages)
	hashes := make([]uint64, len(raw))
	for i := range raw {
		hashes[i] = computeMessageHash(&raw[i])
	}
	var tools map[string]tool.Tool
	if len(req.Tools) > 0 {
		tools = make(map[string]tool.Tool, len(req.Tools))
		for name, t := range req.Tools {
			tools[name] = t
		}
	}
	return RequestSnapshot{
		rawMsgs: raw,
		hashes:  hashes,
		tools:   tools,
	}
}

// sameToolInstance 以浅层值标识比较两个工具实例是否相同：
// 绝不调用 reflect.DeepEqual，绝不解引用指针、遍历 map/slice 元素或读取业务私有共享状态，
// 避免与并发执行的工具逻辑（如 *atomic.Int64 计数器）产生数据竞争，同时正确处理非空 func 字段与独立 map。
func sameToolInstance(a, b tool.Tool) bool {
	if a == nil || b == nil {
		return a == b
	}
	return sameShallowValue(reflect.ValueOf(a), reflect.ValueOf(b))
}

func sameShallowValue(va, vb reflect.Value) bool {
	if !va.IsValid() || !vb.IsValid() {
		return va.IsValid() == vb.IsValid()
	}
	if va.Type() != vb.Type() {
		return false
	}
	switch va.Kind() {
	case reflect.Bool:
		return va.Bool() == vb.Bool()
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return va.Int() == vb.Int()
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return va.Uint() == vb.Uint()
	case reflect.Float32, reflect.Float64:
		return math.Float64bits(va.Float()) == math.Float64bits(vb.Float())
	case reflect.Complex64, reflect.Complex128:
		ca, cb := va.Complex(), vb.Complex()
		return math.Float64bits(real(ca)) == math.Float64bits(real(cb)) &&
			math.Float64bits(imag(ca)) == math.Float64bits(imag(cb))
	case reflect.String:
		return va.String() == vb.String()
	case reflect.Pointer, reflect.UnsafePointer, reflect.Chan:
		return va.Pointer() == vb.Pointer()
	case reflect.Map, reflect.Func:
		return va.IsNil() == vb.IsNil() && va.Pointer() == vb.Pointer()
	case reflect.Slice:
		return va.IsNil() == vb.IsNil() &&
			va.Len() == vb.Len() &&
			va.Cap() == vb.Cap() &&
			va.Pointer() == vb.Pointer()
	case reflect.Interface:
		if va.IsNil() || vb.IsNil() {
			return va.IsNil() == vb.IsNil()
		}
		return sameShallowValue(va.Elem(), vb.Elem())
	case reflect.Array:
		for i := 0; i < va.Len(); i++ {
			if !sameShallowValue(va.Index(i), vb.Index(i)) {
				return false
			}
		}
		return true
	case reflect.Struct:
		for i := 0; i < va.NumField(); i++ {
			if !sameShallowValue(va.Field(i), vb.Field(i)) {
				return false
			}
		}
		return true
	default:
		return false
	}
}

func defaultTagForRole(role model.Role) provenanceTag {
	if role == model.RoleSystem {
		return provenanceTag{
			category: model.ContextCategorySystemPrompt,
			source:   "system_message",
		}
	}
	return provenanceTag{
		category: model.ContextCategoryConversation,
		source:   "history",
	}
}

func newSlotFromMessage(m model.Message, tag provenanceTag) msgSlot {
	mc := cloneSingleMessage(m)
	if tag.category == "" {
		tag = defaultTagForRole(mc.Role)
	}
	slot := msgSlot{
		msg:        mc,
		msgHash:    computeMessageHash(&mc),
		defaultTag: tag,
	}
	if len(mc.Content) > 0 {
		slot.contentSpans = []textSpanInterval{{tag: tag, start: 0, end: len(mc.Content)}}
	}
	if len(mc.ReasoningContent) > 0 {
		slot.reasoningSpans = []textSpanInterval{{tag: tag, start: 0, end: len(mc.ReasoningContent)}}
	}
	if len(mc.ContentParts) > 0 {
		slot.partAttrs = make([]partAttribution, len(mc.ContentParts))
		for i := range mc.ContentParts {
			attr := partAttribution{tag: tag}
			if mc.ContentParts[i].Text != nil && len(*mc.ContentParts[i].Text) > 0 {
				attr.spans = []textSpanInterval{{tag: tag, start: 0, end: len(*mc.ContentParts[i].Text)}}
			}
			slot.partAttrs[i] = attr
		}
	}
	if len(mc.ToolCalls) > 0 {
		slot.toolCallAttrs = make([]toolCallAttribution, len(mc.ToolCalls))
		for i := range mc.ToolCalls {
			attr := toolCallAttribution{metaTag: tag}
			if len(mc.ToolCalls[i].Function.Arguments) > 0 {
				attr.argSpans = []textSpanInterval{{tag: tag, start: 0, end: len(mc.ToolCalls[i].Function.Arguments)}}
			}
			slot.toolCallAttrs[i] = attr
		}
	}
	return slot
}

func cloneSingleMessage(m model.Message) model.Message {
	res := model.CloneMessagesSnapshot([]model.Message{m})
	if len(res) == 0 {
		return model.Message{}
	}
	return res[0]
}

// bindPreprocessSlotsLocked 将 preprocess 阶段记录的 entries 精确绑定到每条消息槽位的各字段字节区间。
func (c *Collector) bindPreprocessSlotsLocked(messages []model.Message) {
	if c.slotsBound {
		return
	}
	clonedMsgs := model.CloneMessagesSnapshot(messages)
	slots := make([]msgSlot, len(clonedMsgs))
	for i := range clonedMsgs {
		slots[i] = msgSlot{
			msg:     clonedMsgs[i],
			msgHash: computeMessageHash(&clonedMsgs[i]),
		}
	}

	if len(c.entries) == 0 {
		for i := range clonedMsgs {
			slots[i] = newSlotFromMessage(clonedMsgs[i], defaultTagForRole(clonedMsgs[i].Role))
		}
		c.slots = slots
		c.slotsBound = true
		return
	}

	// 收集被完整替换的 ToolID（例如 SkillsToolResultRequestProcessor 替换 "loaded: <name>" 短结果）。
	replacedToolIDs := make(map[string]bool)
	for _, e := range c.entries {
		if e.kind == entryKindToolResultReplacement && e.toolID != "" {
			replacedToolIDs[e.toolID] = true
		}
	}

	// Pass 1：绑定完整消息条目（history、injected_context、few_shot、session_recall 等）。
	usedMsgSlot := make([]bool, len(slots))
	for _, e := range c.entries {
		if e.kind != entryKindMessages {
			continue
		}
		tag := provenanceTag{category: e.category, source: e.source, detail: e.detail}
		for _, m := range e.messages {
			idx := findHostSlotForMessage(slots, usedMsgSlot, &m, replacedToolIDs)
			if idx < 0 {
				continue
			}
			usedMsgSlot[idx] = true
			slot := &slots[idx]
			slot.defaultTag = tag
			if len(slot.msg.ReasoningContent) > 0 {
				slot.reasoningSpans = []textSpanInterval{{tag: tag, start: 0, end: len(slot.msg.ReasoningContent)}}
			}
			if len(slot.msg.ContentParts) > 0 {
				slot.partAttrs = make([]partAttribution, len(slot.msg.ContentParts))
				for j := range slot.msg.ContentParts {
					attr := partAttribution{tag: tag}
					if slot.msg.ContentParts[j].Text != nil && len(*slot.msg.ContentParts[j].Text) > 0 {
						attr.spans = []textSpanInterval{{tag: tag, start: 0, end: len(*slot.msg.ContentParts[j].Text)}}
					}
					slot.partAttrs[j] = attr
				}
			}
			if len(slot.msg.ToolCalls) > 0 {
				slot.toolCallAttrs = make([]toolCallAttribution, len(slot.msg.ToolCalls))
				for j := range slot.msg.ToolCalls {
					attr := toolCallAttribution{metaTag: tag}
					if len(slot.msg.ToolCalls[j].Function.Arguments) > 0 {
						attr.argSpans = []textSpanInterval{{tag: tag, start: 0, end: len(slot.msg.ToolCalls[j].Function.Arguments)}}
					}
					slot.toolCallAttrs[j] = attr
				}
			}
			// 若该 Tool 消息将被 ToolResultReplacement 整体替换，不保留旧短结果占位区间。
			if m.Role == model.RoleTool && m.ToolID != "" && replacedToolIDs[m.ToolID] {
				continue
			}
			if len(m.Content) == 0 || len(slot.msg.Content) == 0 {
				continue
			}
			if slot.msg.Content == m.Content {
				slot.contentSpans = []textSpanInterval{{tag: tag, start: 0, end: len(slot.msg.Content)}}
			} else if m.Role == model.RoleUser && strings.HasSuffix(slot.msg.Content, m.Content) {
				// 用户模式摘要前插时，原始用户正文位于末尾。
				start := len(slot.msg.Content) - len(m.Content)
				slot.contentSpans = insertSpanSorted(slot.contentSpans, textSpanInterval{
					tag: tag, start: start, end: len(slot.msg.Content),
				})
			} else if start, end, ok := findUnoccupiedSubstring(slot.msg.Content, slot.contentSpans, m.Content); ok {
				slot.contentSpans = insertSpanSorted(slot.contentSpans, textSpanInterval{
					tag: tag, start: start, end: end,
				})
			}
		}
	}

	// Pass 2：绑定 ToolResultReplacement（整段替换）与 ToolResultInjection（末尾追加）。
	for _, e := range c.entries {
		if e.kind != entryKindToolResultReplacement && e.kind != entryKindToolResultInjection {
			continue
		}
		tag := provenanceTag{category: e.category, source: e.source, detail: e.detail}
		idx := findToolSlotForEntry(slots, e.toolID, e.text)
		if idx < 0 {
			continue
		}
		slot := &slots[idx]
		if e.kind == entryKindToolResultReplacement {
			slot.defaultTag = tag
			if len(slot.msg.Content) > 0 {
				slot.contentSpans = []textSpanInterval{{tag: tag, start: 0, end: len(slot.msg.Content)}}
			}
			continue
		}
		// 追加模式：优先匹配末尾或未占用区间。
		if strings.HasSuffix(slot.msg.Content, e.text) {
			start := len(slot.msg.Content) - len(e.text)
			if !rangeOverlapsSpans(slot.contentSpans, start, len(slot.msg.Content)) {
				slot.contentSpans = insertSpanSorted(slot.contentSpans, textSpanInterval{
					tag: tag, start: start, end: len(slot.msg.Content),
				})
				continue
			}
		}
		if start, end, ok := findUnoccupiedSubstring(slot.msg.Content, slot.contentSpans, e.text); ok {
			slot.contentSpans = insertSpanSorted(slot.contentSpans, textSpanInterval{
				tag: tag, start: start, end: end,
			})
		}
	}

	// Pass 3：绑定所有文本注入条目（Instruction、Identity、GlobalInstruction、Skills、Time、SessionSummary 等）。
	for _, e := range c.entries {
		if e.kind != entryKindText {
			continue
		}
		tag := provenanceTag{category: e.category, source: e.source, detail: e.detail}
		targetRole := model.RoleSystem
		if e.category == model.ContextCategoryConversation &&
			e.source == "session_summary" && e.detail == "user" {
			targetRole = model.RoleUser
		}
		for i := range slots {
			if slots[i].msg.Role != targetRole || len(slots[i].msg.Content) == 0 {
				continue
			}
			if start, end, ok := findUnoccupiedSubstring(slots[i].msg.Content, slots[i].contentSpans, e.text); ok {
				slots[i].contentSpans = insertSpanSorted(slots[i].contentSpans, textSpanInterval{
					tag: tag, start: start, end: end,
				})
				break
			}
		}
	}

	// Pass 4：补齐所有槽位的未覆盖间隙与默认归属，保证四类可计数字段 100% 无缝覆盖。
	for i := range slots {
		finalizeSlotCoverage(&slots[i])
	}

	c.slots = slots
	c.slotsBound = true
}

func findHostSlotForMessage(
	slots []msgSlot,
	used []bool,
	m *model.Message,
	replacedToolIDs map[string]bool,
) int {
	mHash := computeMessageHash(m)
	// 第一轮：所有可计数字段完全一致的精确匹配。
	for i := range slots {
		if used[i] {
			continue
		}
		if slots[i].msgHash == mHash && messagesEqual(&slots[i].msg, m) {
			return i
		}
	}
	// 第二轮：被整体替换短结果的 Tool 消息，按 ToolID 精确绑定。
	if m.Role == model.RoleTool && m.ToolID != "" && replacedToolIDs[m.ToolID] {
		for i := range slots {
			if used[i] {
				continue
			}
			if slots[i].msg.Role == model.RoleTool && slots[i].msg.ToolID == m.ToolID {
				return i
			}
		}
	}
	// 第三轮：同角色、同 ToolID、非 Content 字段一致，且宿主正文包含原消息正文（如用户摘要前插或 Skill 追加）。
	for i := range slots {
		if used[i] {
			continue
		}
		if slots[i].msg.Role != m.Role || slots[i].msg.ToolID != m.ToolID {
			continue
		}
		if slots[i].msg.ReasoningContent != m.ReasoningContent ||
			!contentPartsEqual(slots[i].msg.ContentParts, m.ContentParts) ||
			!toolCallsEqual(slots[i].msg.ToolCalls, m.ToolCalls) {
			continue
		}
		if m.Content == "" || containsText(slots[i].msg.Content, m.Content) {
			return i
		}
	}
	return -1
}

func findToolSlotForEntry(slots []msgSlot, toolID, text string) int {
	if toolID != "" {
		for i := range slots {
			if slots[i].msg.Role == model.RoleTool && slots[i].msg.ToolID == toolID {
				return i
			}
		}
	}
	for i := range slots {
		if slots[i].msg.Role == model.RoleTool && containsText(slots[i].msg.Content, text) {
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

// findUnoccupiedSubstring 在 haystack 中尚未被 occupied 覆盖的间隙里按顺序查找 needle（或去空白版本）。
func findUnoccupiedSubstring(
	haystack string,
	occupied []textSpanInterval,
	needle string,
) (int, int, bool) {
	if needle == "" || haystack == "" {
		return 0, 0, false
	}
	tryFind := func(sub string) (int, int, bool) {
		if sub == "" {
			return 0, 0, false
		}
		pos := 0
		for _, sp := range occupied {
			if sp.start > pos {
				if rel := strings.Index(haystack[pos:sp.start], sub); rel >= 0 {
					return pos + rel, pos + rel + len(sub), true
				}
			}
			if sp.end > pos {
				pos = sp.end
			}
		}
		if pos < len(haystack) {
			if rel := strings.Index(haystack[pos:], sub); rel >= 0 {
				return pos + rel, pos + rel + len(sub), true
			}
		}
		return 0, 0, false
	}
	if s, e, ok := tryFind(needle); ok {
		return s, e, true
	}
	trimmed := strings.TrimSpace(needle)
	if trimmed != "" && trimmed != needle {
		return tryFind(trimmed)
	}
	return 0, 0, false
}

func rangeOverlapsSpans(spans []textSpanInterval, start, end int) bool {
	for _, sp := range spans {
		if sp.start < end && start < sp.end {
			return true
		}
	}
	return false
}

func insertSpanSorted(spans []textSpanInterval, sp textSpanInterval) []textSpanInterval {
	if sp.end <= sp.start {
		return spans
	}
	idx := sort.Search(len(spans), func(i int) bool {
		return spans[i].start >= sp.start
	})
	spans = append(spans, textSpanInterval{})
	copy(spans[idx+1:], spans[idx:])
	spans[idx] = sp
	return spans
}

func finalizeSlotCoverage(slot *msgSlot) {
	if slot.defaultTag.category == "" {
		if len(slot.contentSpans) > 0 {
			slot.defaultTag = slot.contentSpans[0].tag
		} else {
			slot.defaultTag = defaultTagForRole(slot.msg.Role)
		}
	}

	// 补齐 Content 的所有间隙（如处理器之间拼接的 "\n\n" 分隔符），形成无缝分区。
	if content := slot.msg.Content; len(content) > 0 {
		if len(slot.contentSpans) == 0 {
			slot.contentSpans = []textSpanInterval{{tag: slot.defaultTag, start: 0, end: len(content)}}
		} else {
			filled := make([]textSpanInterval, 0, len(slot.contentSpans)*2)
			pos := 0
			for _, sp := range slot.contentSpans {
				if sp.start > pos {
					gap := content[pos:sp.start]
					if strings.TrimSpace(gap) == "" {
						// 纯空白分隔符：用户模式摘要前插时归左段，其余处理器后拼时归右段。
						if len(filled) > 0 && slot.msg.Role == model.RoleUser &&
							filled[len(filled)-1].tag.source == "session_summary" {
							filled[len(filled)-1].end = sp.start
						} else {
							sp.start = pos
						}
					} else {
						filled = appendSpanMerged(filled, textSpanInterval{
							tag:   slot.defaultTag,
							start: pos,
							end:   sp.start,
						})
					}
				}
				filled = appendSpanMerged(filled, sp)
				pos = sp.end
			}
			if pos < len(content) {
				gap := content[pos:]
				if strings.TrimSpace(gap) == "" && len(filled) > 0 {
					filled[len(filled)-1].end = len(content)
				} else {
					filled = appendSpanMerged(filled, textSpanInterval{
						tag:   slot.defaultTag,
						start: pos,
						end:   len(content),
					})
				}
			}
			slot.contentSpans = filled
		}
	} else {
		slot.contentSpans = nil
	}

	if len(slot.msg.ReasoningContent) > 0 && len(slot.reasoningSpans) == 0 {
		slot.reasoningSpans = []textSpanInterval{{
			tag:   slot.defaultTag,
			start: 0,
			end:   len(slot.msg.ReasoningContent),
		}}
	}
	if len(slot.msg.ContentParts) > 0 && len(slot.partAttrs) != len(slot.msg.ContentParts) {
		slot.partAttrs = make([]partAttribution, len(slot.msg.ContentParts))
		for i := range slot.msg.ContentParts {
			attr := partAttribution{tag: slot.defaultTag}
			if slot.msg.ContentParts[i].Text != nil && len(*slot.msg.ContentParts[i].Text) > 0 {
				attr.spans = []textSpanInterval{{
					tag:   slot.defaultTag,
					start: 0,
					end:   len(*slot.msg.ContentParts[i].Text),
				}}
			}
			slot.partAttrs[i] = attr
		}
	}
	if len(slot.msg.ToolCalls) > 0 && len(slot.toolCallAttrs) != len(slot.msg.ToolCalls) {
		slot.toolCallAttrs = make([]toolCallAttribution, len(slot.msg.ToolCalls))
		for i := range slot.msg.ToolCalls {
			attr := toolCallAttribution{metaTag: slot.defaultTag}
			if len(slot.msg.ToolCalls[i].Function.Arguments) > 0 {
				attr.argSpans = []textSpanInterval{{
					tag:   slot.defaultTag,
					start: 0,
					end:   len(slot.msg.ToolCalls[i].Function.Arguments),
				}}
			}
			slot.toolCallAttrs[i] = attr
		}
	}
}

// RecordPluginDelta 根据前后请求快照，在逐消息逐字段区间视图上精确更新增删改归因与工具来源。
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

	if !c.slotsBound {
		c.bindPreprocessSlotsLocked(before.rawMsgs)
	}

	// 1. 追踪插件或 BeforeModel 回调对 req.Tools 的新增、替换与删除（仅浅层判等，绝不读取私有共享字段）。
	c.recordToolMapDeltaLocked(pluginName, before.tools, req.Tools)

	// 若槽位长度与 before 快照不一致，防御性按 before 重新对齐。
	if len(c.slots) != len(before.rawMsgs) {
		c.slotsBound = false
		c.bindPreprocessSlotsLocked(before.rawMsgs)
	}

	afterMsgs := req.Messages
	afterHashes := make([]uint64, len(afterMsgs))
	for i := range afterMsgs {
		afterHashes[i] = computeMessageHash(&afterMsgs[i])
	}

	// 2. 精确剥离公共前缀与公共后缀（含 Content、ReasoningContent、ContentParts、ToolCalls 全字段）。
	prefix := 0
	for prefix < len(before.rawMsgs) && prefix < len(afterMsgs) &&
		before.hashes[prefix] == afterHashes[prefix] &&
		messagesEqual(&before.rawMsgs[prefix], &afterMsgs[prefix]) {
		prefix++
	}
	suffix := 0
	for suffix < len(before.rawMsgs)-prefix && suffix < len(afterMsgs)-prefix {
		bi := len(before.rawMsgs) - 1 - suffix
		ai := len(afterMsgs) - 1 - suffix
		if before.hashes[bi] != afterHashes[ai] || !messagesEqual(&before.rawMsgs[bi], &afterMsgs[ai]) {
			break
		}
		suffix++
	}

	beforeSlotsMid := c.slots[prefix : len(c.slots)-suffix]
	afterMsgsMid := afterMsgs[prefix : len(afterMsgs)-suffix]
	afterHashesMid := afterHashes[prefix : len(afterHashes)-suffix]
	if len(beforeSlotsMid) == 0 && len(afterMsgsMid) == 0 {
		return
	}

	editTagForRole := func(r model.Role) provenanceTag {
		cat := category
		if r != model.RoleSystem && pluginName == "" && source == "before_model_callback" {
			cat = model.ContextCategoryConversation
		}
		return provenanceTag{category: cat, source: source, detail: pluginName}
	}

	// 3. 在中间差异区间先通过 LCS 锁定所有未变化消息锚点（解决首尾同时插入/中间移位），
	//    再在相邻锚点之间的子区间内按角色与内容相似度配对原地编辑、新增和删除。
	newMidSlots := alignAndEditSlots(beforeSlotsMid, afterMsgsMid, afterHashesMid, editTagForRole)

	updated := make([]msgSlot, 0, prefix+len(newMidSlots)+suffix)
	updated = append(updated, c.slots[:prefix]...)
	updated = append(updated, newMidSlots...)
	updated = append(updated, c.slots[len(c.slots)-suffix:]...)
	c.slots = updated
}

func (c *Collector) recordToolMapDeltaLocked(
	pluginName string,
	beforeTools map[string]tool.Tool,
	afterTools map[string]tool.Tool,
) {
	if pluginName != "" {
		for name, t := range afterTools {
			prev, existed := beforeTools[name]
			if !existed || !sameToolInstance(prev, t) {
				if c.dynamicToolMeta == nil {
					c.dynamicToolMeta = make(map[string]tool.ToolMetadata)
				}
				c.dynamicToolMeta[name] = tool.ToolMetadata{
					Source: tool.SourcePlugin,
					Group:  pluginName,
				}
				delete(c.clearedToolOrigins, name)
			}
		}
		for name := range beforeTools {
			if _, ok := afterTools[name]; !ok {
				delete(c.dynamicToolMeta, name)
				if c.clearedToolOrigins == nil {
					c.clearedToolOrigins = make(map[string]bool)
				}
				c.clearedToolOrigins[name] = true
			}
		}
		return
	}

	// 非插件的普通 BeforeModel 回调新增、替换或删除工具时，清除原有的插件/扩展来源标记。
	for name, t := range afterTools {
		prev, existed := beforeTools[name]
		if !existed || !sameToolInstance(prev, t) {
			delete(c.dynamicToolMeta, name)
			if c.clearedToolOrigins == nil {
				c.clearedToolOrigins = make(map[string]bool)
			}
			c.clearedToolOrigins[name] = true
		}
	}
	for name := range beforeTools {
		if _, ok := afterTools[name]; !ok {
			delete(c.dynamicToolMeta, name)
			if c.clearedToolOrigins == nil {
				c.clearedToolOrigins = make(map[string]bool)
			}
			c.clearedToolOrigins[name] = true
		}
	}
}

type indexPair struct {
	b int
	a int
}

// findExactMessageAnchors 使用 LCS 在中间差异窗口内找到所有完全未变化的原有消息锚点。
func findExactMessageAnchors(
	beforeSlots []msgSlot,
	afterMsgs []model.Message,
	afterHashes []uint64,
) []indexPair {
	m, n := len(beforeSlots), len(afterMsgs)
	if m == 0 || n == 0 {
		return nil
	}
	// 超大消息窗口降级为基于哈希桶的有序贪心匹配，防止 O(m*n) 内存膨胀。
	if m*n > 40000 {
		buckets := make(map[uint64][]int, m)
		for i := range beforeSlots {
			buckets[beforeSlots[i].msgHash] = append(buckets[beforeSlots[i].msgHash], i)
		}
		var anchors []indexPair
		lastB := -1
		for j := range afterMsgs {
			for _, i := range buckets[afterHashes[j]] {
				if i > lastB && messagesEqual(&beforeSlots[i].msg, &afterMsgs[j]) {
					anchors = append(anchors, indexPair{b: i, a: j})
					lastB = i
					break
				}
			}
		}
		return anchors
	}

	dp := make([]int, (m+1)*(n+1))
	stride := n + 1
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if beforeSlots[i].msgHash == afterHashes[j] &&
				messagesEqual(&beforeSlots[i].msg, &afterMsgs[j]) {
				dp[i*stride+j] = dp[(i+1)*stride+(j+1)] + 1
			} else {
				down := dp[(i+1)*stride+j]
				right := dp[i*stride+(j+1)]
				if down >= right {
					dp[i*stride+j] = down
				} else {
					dp[i*stride+j] = right
				}
			}
		}
	}

	anchors := make([]indexPair, 0, dp[0])
	i, j := 0, 0
	for i < m && j < n {
		if beforeSlots[i].msgHash == afterHashes[j] &&
			messagesEqual(&beforeSlots[i].msg, &afterMsgs[j]) {
			anchors = append(anchors, indexPair{b: i, a: j})
			i++
			j++
		} else if dp[(i+1)*stride+j] >= dp[i*stride+(j+1)] {
			i++
		} else {
			j++
		}
	}
	return anchors
}

func alignAndEditSlots(
	beforeSlots []msgSlot,
	afterMsgs []model.Message,
	afterHashes []uint64,
	editTagForRole func(model.Role) provenanceTag,
) []msgSlot {
	anchors := findExactMessageAnchors(beforeSlots, afterMsgs, afterHashes)
	out := make([]msgSlot, 0, len(afterMsgs))
	prevB, prevA := 0, 0
	for _, anc := range anchors {
		out = append(out, alignGapEdits(
			beforeSlots[prevB:anc.b],
			afterMsgs[prevA:anc.a],
			editTagForRole,
		)...)
		out = append(out, cloneSlot(beforeSlots[anc.b]))
		prevB = anc.b + 1
		prevA = anc.a + 1
	}
	out = append(out, alignGapEdits(
		beforeSlots[prevB:],
		afterMsgs[prevA:],
		editTagForRole,
	)...)
	return out
}

// alignGapEdits 对相邻精确锚点之间的差异片段按 (Role, ToolID) 与内容相似度做保序最优配对。
func alignGapEdits(
	bSlots []msgSlot,
	aMsgs []model.Message,
	editTagForRole func(model.Role) provenanceTag,
) []msgSlot {
	if len(aMsgs) == 0 {
		return nil
	}
	if len(bSlots) == 0 {
		out := make([]msgSlot, len(aMsgs))
		for i := range aMsgs {
			out[i] = newSlotFromMessage(aMsgs[i], editTagForRole(aMsgs[i].Role))
		}
		return out
	}

	m, n := len(bSlots), len(aMsgs)
	if m == 1 && n == 1 && canPairMessage(&bSlots[0].msg, &aMsgs[0]) {
		return []msgSlot{applyMessageEdit(bSlots[0], aMsgs[0], editTagForRole(aMsgs[0].Role))}
	}

	var pairs []indexPair
	if m*n <= 10000 {
		dp := make([]int, (m+1)*(n+1))
		stride := n + 1
		for i := m - 1; i >= 0; i-- {
			for j := n - 1; j >= 0; j-- {
				best := dp[(i+1)*stride+j]
				if right := dp[i*stride+(j+1)]; right > best {
					best = right
				}
				if canPairMessage(&bSlots[i].msg, &aMsgs[j]) {
					score := messagePairScore(&bSlots[i].msg, &aMsgs[j]) + dp[(i+1)*stride+(j+1)]
					if score > best {
						best = score
					}
				}
				dp[i*stride+j] = best
			}
		}
		i, j := 0, 0
		for i < m && j < n {
			if canPairMessage(&bSlots[i].msg, &aMsgs[j]) &&
				dp[i*stride+j] == messagePairScore(&bSlots[i].msg, &aMsgs[j])+dp[(i+1)*stride+(j+1)] {
				pairs = append(pairs, indexPair{b: i, a: j})
				i++
				j++
			} else if dp[(i+1)*stride+j] >= dp[i*stride+(j+1)] {
				i++
			} else {
				j++
			}
		}
	} else {
		i, j := 0, 0
		for i < m && j < n {
			if canPairMessage(&bSlots[i].msg, &aMsgs[j]) {
				pairs = append(pairs, indexPair{b: i, a: j})
				i++
				j++
			} else {
				j++
			}
		}
	}

	matchedA := make(map[int]int, len(pairs))
	for _, p := range pairs {
		matchedA[p.a] = p.b
	}
	out := make([]msgSlot, 0, n)
	for j := range aMsgs {
		tag := editTagForRole(aMsgs[j].Role)
		if bi, ok := matchedA[j]; ok {
			out = append(out, applyMessageEdit(bSlots[bi], aMsgs[j], tag))
		} else {
			out = append(out, newSlotFromMessage(aMsgs[j], tag))
		}
	}
	return out
}

func canPairMessage(before, after *model.Message) bool {
	return before.Role == after.Role && before.ToolID == after.ToolID
}

func messagePairScore(before, after *model.Message) int {
	score := 1
	score += sharedEdgeBytes(before.Content, after.Content)
	score += sharedEdgeBytes(before.ReasoningContent, after.ReasoningContent)
	if len(before.ContentParts) > 0 && len(after.ContentParts) > 0 {
		score += 4
	}
	if len(before.ToolCalls) > 0 && len(after.ToolCalls) > 0 {
		score += 4
	}
	return score
}

func sharedEdgeBytes(a, b string) int {
	if a == "" || b == "" {
		return 0
	}
	p := 0
	for p < len(a) && p < len(b) && a[p] == b[p] {
		p++
	}
	s := 0
	for s < len(a)-p && s < len(b)-p && a[len(a)-1-s] == b[len(b)-1-s] {
		s++
	}
	return p + s
}

// applyMessageEdit 独立更新配对消息槽位的四个可计数字段，互不干扰：
// 替换 Content 不会丢失未改动的 ContentParts；修改或删除 ContentParts/ToolCalls 也不会残留旧归属。
func applyMessageEdit(before msgSlot, afterMsg model.Message, editTag provenanceTag) msgSlot {
	slot := cloneSlot(before)
	after := cloneSingleMessage(afterMsg)

	if slot.msg.Content != after.Content {
		slot.contentSpans = applyStringEdit(slot.msg.Content, after.Content, slot.contentSpans, editTag)
	}
	if slot.msg.ReasoningContent != after.ReasoningContent {
		slot.reasoningSpans = applyStringEdit(slot.msg.ReasoningContent, after.ReasoningContent, slot.reasoningSpans, editTag)
	}
	if !contentPartsEqual(slot.msg.ContentParts, after.ContentParts) {
		slot.partAttrs = applyContentPartsEdit(slot.msg.ContentParts, slot.partAttrs, after.ContentParts, editTag)
	}
	if !toolCallsEqual(slot.msg.ToolCalls, after.ToolCalls) {
		slot.toolCallAttrs = applyToolCallsEdit(slot.msg.ToolCalls, slot.toolCallAttrs, after.ToolCalls, editTag)
	}

	slot.msg = after
	slot.msgHash = computeMessageHash(&slot.msg)
	return slot
}

func applyContentPartsEdit(
	beforeParts []model.ContentPart,
	beforeAttrs []partAttribution,
	afterParts []model.ContentPart,
	editTag provenanceTag,
) []partAttribution {
	if len(afterParts) == 0 {
		return nil
	}
	newPartAttr := func(p model.ContentPart) partAttribution {
		attr := partAttribution{tag: editTag}
		if p.Text != nil && len(*p.Text) > 0 {
			attr.spans = []textSpanInterval{{tag: editTag, start: 0, end: len(*p.Text)}}
		}
		return attr
	}
	if len(beforeParts) == 0 || len(beforeAttrs) != len(beforeParts) {
		out := make([]partAttribution, len(afterParts))
		for i := range afterParts {
			out[i] = newPartAttr(afterParts[i])
		}
		return out
	}

	// 公共前缀与公共后缀精确匹配未改动块。
	prefix := 0
	for prefix < len(beforeParts) && prefix < len(afterParts) &&
		contentPartEqual(&beforeParts[prefix], &afterParts[prefix]) {
		prefix++
	}
	suffix := 0
	for suffix < len(beforeParts)-prefix && suffix < len(afterParts)-prefix &&
		contentPartEqual(&beforeParts[len(beforeParts)-1-suffix], &afterParts[len(afterParts)-1-suffix]) {
		suffix++
	}

	bMid := beforeParts[prefix : len(beforeParts)-suffix]
	aMid := afterParts[prefix : len(afterParts)-suffix]
	bAttrsMid := beforeAttrs[prefix : len(beforeAttrs)-suffix]

	out := make([]partAttribution, 0, len(afterParts))
	for i := 0; i < prefix; i++ {
		out = append(out, clonePartAttr(beforeAttrs[i]))
	}

	// 在中间区域对相同类型的文本块按序配对应用精确字节区间编辑，非匹配项视作新增/删除。
	usedB := make([]bool, len(bMid))
	for j := range aMid {
		ap := aMid[j]
		// 优先寻找完全相等的未占用旧块（应对中间插入/重排）。
		matchedExact := -1
		for i := range bMid {
			if !usedB[i] && contentPartEqual(&bMid[i], &ap) {
				matchedExact = i
				break
			}
		}
		if matchedExact >= 0 {
			usedB[matchedExact] = true
			out = append(out, clonePartAttr(bAttrsMid[matchedExact]))
			continue
		}
		// 其次按最大边缘文本相似度配对同类型文本块执行区间编辑。
		matchedText := -1
		bestOverlap := -1
		if ap.Text != nil {
			for i := range bMid {
				if !usedB[i] && bMid[i].Type == ap.Type && bMid[i].Text != nil {
					if ov := sharedEdgeBytes(*bMid[i].Text, *ap.Text); ov > bestOverlap {
						bestOverlap = ov
						matchedText = i
					}
				}
			}
		}
		if matchedText >= 0 {
			usedB[matchedText] = true
			attr := clonePartAttr(bAttrsMid[matchedText])
			attr.spans = applyStringEdit(*bMid[matchedText].Text, *ap.Text, attr.spans, editTag)
			if len(attr.spans) == 1 {
				attr.tag = attr.spans[0].tag
			}
			out = append(out, attr)
			continue
		}
		out = append(out, newPartAttr(ap))
	}

	for i := len(beforeAttrs) - suffix; i < len(beforeAttrs); i++ {
		out = append(out, clonePartAttr(beforeAttrs[i]))
	}
	return out
}

func applyToolCallsEdit(
	beforeTCs []model.ToolCall,
	beforeAttrs []toolCallAttribution,
	afterTCs []model.ToolCall,
	editTag provenanceTag,
) []toolCallAttribution {
	if len(afterTCs) == 0 {
		return nil
	}
	newTCAttr := func(tc model.ToolCall) toolCallAttribution {
		attr := toolCallAttribution{metaTag: editTag}
		if len(tc.Function.Arguments) > 0 {
			attr.argSpans = []textSpanInterval{{tag: editTag, start: 0, end: len(tc.Function.Arguments)}}
		}
		return attr
	}
	if len(beforeTCs) == 0 || len(beforeAttrs) != len(beforeTCs) {
		out := make([]toolCallAttribution, len(afterTCs))
		for i := range afterTCs {
			out[i] = newTCAttr(afterTCs[i])
		}
		return out
	}

	usedB := make([]bool, len(beforeTCs))
	out := make([]toolCallAttribution, 0, len(afterTCs))
	for j := range afterTCs {
		atc := afterTCs[j]
		matched := -1
		// 优先按 ID 精确匹配，其次按相同位置回退匹配。
		if atc.ID != "" {
			for i := range beforeTCs {
				if !usedB[i] && beforeTCs[i].ID == atc.ID {
					matched = i
					break
				}
			}
		}
		if matched < 0 && j < len(beforeTCs) && !usedB[j] {
			matched = j
		}
		if matched < 0 {
			out = append(out, newTCAttr(atc))
			continue
		}
		usedB[matched] = true
		btc := beforeTCs[matched]
		if toolCallEqual(&btc, &atc) {
			out = append(out, cloneToolCallAttr(beforeAttrs[matched]))
			continue
		}
		attr := cloneToolCallAttr(beforeAttrs[matched])
		if btc.Type != atc.Type || btc.ID != atc.ID ||
			btc.Function.Name != atc.Function.Name ||
			btc.Function.Description != atc.Function.Description {
			attr.metaTag = editTag
		}
		oldArgs := string(btc.Function.Arguments)
		newArgs := string(atc.Function.Arguments)
		if oldArgs != newArgs {
			attr.argSpans = applyStringEdit(oldArgs, newArgs, attr.argSpans, editTag)
		}
		out = append(out, attr)
	}
	return out
}

// diffByteRange 按完整 UTF-8 rune 边界计算 before -> after 的最小差异区间：
// before[editStart:editEnd] 被替换为 after[editStart:editStart+insLen]。
func diffByteRange(before, after string) (editStart, editEnd, insLen int) {
	prefix := 0
	for prefix < len(before) && prefix < len(after) {
		rb, sb := utf8.DecodeRuneInString(before[prefix:])
		ra, sa := utf8.DecodeRuneInString(after[prefix:])
		if rb != ra || sb != sa {
			break
		}
		prefix += sb
	}
	suffix := 0
	remBefore := len(before) - prefix
	remAfter := len(after) - prefix
	for suffix < remBefore && suffix < remAfter {
		rb, sb := utf8.DecodeLastRuneInString(before[:len(before)-suffix])
		ra, sa := utf8.DecodeLastRuneInString(after[:len(after)-suffix])
		if rb != ra || sb != sa {
			break
		}
		suffix += sb
	}
	editStart = prefix
	editEnd = len(before) - suffix
	insLen = len(after) - prefix - suffix
	return editStart, editEnd, insLen
}

// applyStringEdit 将 before -> after 的文本编辑按精确字节区间映射到 spans 上：
//   - 与删除区间 [editStart, editEnd) 重叠的旧区间按交集裁剪（支持跨多来源删除与重复文本定位删除）；
//   - 若同一次回调同时在原文本前后包裹新增内容（before 整体作为子串保留在 after 中），保留所有原区间；
//   - 插入区间 [editStart, editStart+insLen) 归属 editTag，右侧区间按净位移 delta 平移。
func applyStringEdit(
	before, after string,
	spans []textSpanInterval,
	editTag provenanceTag,
) []textSpanInterval {
	if before == after {
		return spans
	}
	if len(after) == 0 {
		return nil
	}
	if len(before) == 0 {
		return []textSpanInterval{{tag: editTag, start: 0, end: len(after)}}
	}

	editStart, editEnd, insLen := diffByteRange(before, after)

	// 处理单次回调同时前插与后追加（原文本完整保留在 after 中间）。
	if editStart == 0 && editEnd == len(before) && len(after) > len(before) {
		if idx := strings.Index(after, before); idx > 0 {
			out := make([]textSpanInterval, 0, len(spans)+2)
			out = appendSpanMerged(out, textSpanInterval{tag: editTag, start: 0, end: idx})
			for _, sp := range spans {
				if sp.end > sp.start {
					out = appendSpanMerged(out, textSpanInterval{
						tag:   sp.tag,
						start: sp.start + idx,
						end:   sp.end + idx,
					})
				}
			}
			if idx+len(before) < len(after) {
				out = appendSpanMerged(out, textSpanInterval{
					tag:   editTag,
					start: idx + len(before),
					end:   len(after),
				})
			}
			return out
		}
	}

	delta := insLen - (editEnd - editStart)
	out := make([]textSpanInterval, 0, len(spans)+2)
	inserted := false
	insertNew := func() {
		if inserted || insLen <= 0 {
			return
		}
		inserted = true
		out = appendSpanMerged(out, textSpanInterval{
			tag:   editTag,
			start: editStart,
			end:   editStart + insLen,
		})
	}

	for _, sp := range spans {
		if sp.end <= sp.start {
			continue
		}
		if sp.start < editStart {
			leftEnd := sp.end
			if leftEnd > editStart {
				leftEnd = editStart
			}
			if leftEnd > sp.start {
				out = appendSpanMerged(out, textSpanInterval{
					tag:   sp.tag,
					start: sp.start,
					end:   leftEnd,
				})
			}
		}
		if sp.end >= editStart && !inserted {
			insertNew()
		}
		if sp.end > editEnd {
			rightStart := sp.start
			if rightStart < editEnd {
				rightStart = editEnd
			}
			if sp.end > rightStart {
				out = appendSpanMerged(out, textSpanInterval{
					tag:   sp.tag,
					start: rightStart + delta,
					end:   sp.end + delta,
				})
			}
		}
	}
	insertNew()
	return out
}

func appendSpanMerged(out []textSpanInterval, sp textSpanInterval) []textSpanInterval {
	if sp.end <= sp.start {
		return out
	}
	if n := len(out); n > 0 && out[n-1].tag == sp.tag && out[n-1].end == sp.start {
		out[n-1].end = sp.end
		return out
	}
	return append(out, sp)
}

func clonePartAttr(a partAttribution) partAttribution {
	cp := partAttribution{tag: a.tag}
	if len(a.spans) > 0 {
		cp.spans = make([]textSpanInterval, len(a.spans))
		copy(cp.spans, a.spans)
	}
	return cp
}

func cloneToolCallAttr(a toolCallAttribution) toolCallAttribution {
	cp := toolCallAttribution{metaTag: a.metaTag}
	if len(a.argSpans) > 0 {
		cp.argSpans = make([]textSpanInterval, len(a.argSpans))
		copy(cp.argSpans, a.argSpans)
	}
	return cp
}

func cloneSlot(s msgSlot) msgSlot {
	cp := msgSlot{
		msg:        cloneSingleMessage(s.msg),
		msgHash:    s.msgHash,
		defaultTag: s.defaultTag,
	}
	if len(s.contentSpans) > 0 {
		cp.contentSpans = make([]textSpanInterval, len(s.contentSpans))
		copy(cp.contentSpans, s.contentSpans)
	}
	if len(s.reasoningSpans) > 0 {
		cp.reasoningSpans = make([]textSpanInterval, len(s.reasoningSpans))
		copy(cp.reasoningSpans, s.reasoningSpans)
	}
	if len(s.partAttrs) > 0 {
		cp.partAttrs = make([]partAttribution, len(s.partAttrs))
		for i := range s.partAttrs {
			cp.partAttrs[i] = clonePartAttr(s.partAttrs[i])
		}
	}
	if len(s.toolCallAttrs) > 0 {
		cp.toolCallAttrs = make([]toolCallAttribution, len(s.toolCallAttrs))
		for i := range s.toolCallAttrs {
			cp.toolCallAttrs[i] = cloneToolCallAttr(s.toolCallAttrs[i])
		}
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

// singleTagOfSlot 检查消息槽位的所有非空字段是否归属同一个来源；
// 若是，则直接对整条原始消息调用一次 CountTokens，避免拆分计数带来的舍入偏差。
func singleTagOfSlot(slot *msgSlot) (provenanceTag, bool) {
	var tag provenanceTag
	set := false
	check := func(t provenanceTag) bool {
		if !set {
			tag = t
			set = true
			return true
		}
		return tag == t
	}
	if len(slot.msg.Content) > 0 {
		for _, sp := range slot.contentSpans {
			if sp.end > sp.start && !check(sp.tag) {
				return provenanceTag{}, false
			}
		}
	}
	if len(slot.msg.ReasoningContent) > 0 {
		for _, sp := range slot.reasoningSpans {
			if sp.end > sp.start && !check(sp.tag) {
				return provenanceTag{}, false
			}
		}
	}
	for i := range slot.msg.ContentParts {
		if i >= len(slot.partAttrs) {
			return provenanceTag{}, false
		}
		attr := &slot.partAttrs[i]
		if slot.msg.ContentParts[i].Text != nil && len(*slot.msg.ContentParts[i].Text) > 0 {
			for _, sp := range attr.spans {
				if sp.end > sp.start && !check(sp.tag) {
					return provenanceTag{}, false
				}
			}
		} else if !check(attr.tag) {
			return provenanceTag{}, false
		}
	}
	for i := range slot.msg.ToolCalls {
		if i >= len(slot.toolCallAttrs) {
			return provenanceTag{}, false
		}
		attr := &slot.toolCallAttrs[i]
		if !check(attr.metaTag) {
			return provenanceTag{}, false
		}
		if len(slot.msg.ToolCalls[i].Function.Arguments) > 0 {
			for _, sp := range attr.argSpans {
				if sp.end > sp.start && !check(sp.tag) {
					return provenanceTag{}, false
				}
			}
		}
	}
	return tag, set
}

type tagTextGroup struct {
	tag  provenanceTag
	text string
}

// groupTextSpansByTag 按首次出现顺序汇总同一来源的所有区间切片，避免中间插入拆段造成重复下取整偏差。
func groupTextSpansByTag(full string, spans []textSpanInterval) []tagTextGroup {
	if len(full) == 0 || len(spans) == 0 {
		return nil
	}
	order := make([]provenanceTag, 0, len(spans))
	builders := make(map[provenanceTag]*strings.Builder, len(spans))
	for _, sp := range spans {
		s, e := sp.start, sp.end
		if s < 0 {
			s = 0
		}
		if e > len(full) {
			e = len(full)
		}
		if e <= s {
			continue
		}
		b, exists := builders[sp.tag]
		if !exists {
			b = &strings.Builder{}
			builders[sp.tag] = b
			order = append(order, sp.tag)
		}
		b.WriteString(full[s:e])
	}
	out := make([]tagTextGroup, 0, len(order))
	for _, tag := range order {
		if txt := builders[tag].String(); txt != "" {
			out = append(out, tagTextGroup{tag: tag, text: txt})
		}
	}
	return out
}

func countSlotSpans(ctx context.Context, counter model.TokenCounter, slots []msgSlot) []model.ContextSegment {
	segments := make([]model.ContextSegment, 0, len(slots)*2)
	addSeg := func(tag provenanceTag, tokens int) {
		if tokens <= 0 {
			return
		}
		segments = append(segments, model.ContextSegment{
			Category:        tag.category,
			Source:          tag.source,
			Detail:          tag.detail,
			EstimatedTokens: tokens,
		})
	}

	for i := range slots {
		slot := &slots[i]
		// 单来源快路径：直接对整条原始消息计一次 Token，精确匹配模型侧计数行为。
		if tag, ok := singleTagOfSlot(slot); ok {
			if t, err := counter.CountTokens(ctx, slot.msg); err == nil && t > 0 {
				addSeg(tag, t)
			}
			continue
		}

		// 1. 统计 Content 各来源区间。
		for _, grp := range groupTextSpansByTag(slot.msg.Content, slot.contentSpans) {
			if t, err := counter.CountTokens(ctx, model.Message{
				Role:    slot.msg.Role,
				Content: grp.text,
			}); err == nil && t > 0 {
				addSeg(grp.tag, t)
			}
		}

		// 2. 统计 ReasoningContent 各来源区间。
		for _, grp := range groupTextSpansByTag(slot.msg.ReasoningContent, slot.reasoningSpans) {
			if t, err := counter.CountTokens(ctx, model.Message{
				Role:             slot.msg.Role,
				ReasoningContent: grp.text,
			}); err == nil && t > 0 {
				addSeg(grp.tag, t)
			}
		}

		// 3. 逐块统计 ContentParts。
		for j := range slot.msg.ContentParts {
			p := slot.msg.ContentParts[j]
			tag := slot.defaultTag
			var spans []textSpanInterval
			if j < len(slot.partAttrs) {
				tag = slot.partAttrs[j].tag
				spans = slot.partAttrs[j].spans
			}
			if p.Text != nil && len(*p.Text) > 0 && len(spans) > 0 {
				groups := groupTextSpansByTag(*p.Text, spans)
				for _, grp := range groups {
					txt := grp.text
					if t, err := counter.CountTokens(ctx, model.Message{
						Role: slot.msg.Role,
						ContentParts: []model.ContentPart{{
							Type: p.Type,
							Text: &txt,
						}},
					}); err == nil && t > 0 {
						addSeg(grp.tag, t)
					}
				}
			} else {
				if t, err := counter.CountTokens(ctx, model.Message{
					Role:         slot.msg.Role,
					ContentParts: []model.ContentPart{p},
				}); err == nil && t > 0 {
					addSeg(tag, t)
				}
			}
		}

		// 4. 逐调用统计 ToolCalls。
		for j := range slot.msg.ToolCalls {
			tc := slot.msg.ToolCalls[j]
			attr := toolCallAttribution{metaTag: slot.defaultTag}
			if j < len(slot.toolCallAttrs) {
				attr = slot.toolCallAttrs[j]
			}
			totalTC, err := counter.CountTokens(ctx, model.Message{
				Role:      slot.msg.Role,
				ToolCalls: []model.ToolCall{tc},
			})
			if err != nil || totalTC <= 0 {
				continue
			}
			argsStr := string(tc.Function.Arguments)
			groups := groupTextSpansByTag(argsStr, attr.argSpans)
			// 判断参数是否全部与 metaTag 一致（绝大多数情况）。
			allMeta := true
			for _, grp := range groups {
				if grp.tag != attr.metaTag {
					allMeta = false
					break
				}
			}
			if allMeta {
				addSeg(attr.metaTag, totalTC)
				continue
			}
			nonMetaTotal := 0
			for _, grp := range groups {
				if grp.tag == attr.metaTag {
					continue
				}
				if dt, dErr := counter.CountTokens(ctx, model.Message{
					Role:    slot.msg.Role,
					Content: grp.text,
				}); dErr == nil && dt > 0 {
					if nonMetaTotal+dt > totalTC {
						dt = totalTC - nonMetaTotal
					}
					if dt > 0 {
						addSeg(grp.tag, dt)
						nonMetaTotal += dt
					}
				}
			}
			if rem := totalTC - nonMetaTotal; rem > 0 {
				addSeg(attr.metaTag, rem)
			}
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

	// 按确定性绑定优先级解析工具来源元数据并统计 req.Tools 的 JSON Schema Token 占用。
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
// 1. 若 failover / hedge 上报了实际获胜候选模型与不可变消息快照，采用该候选模型的窗口上限与消息；
// 2. 通过全字段 FNV-1a 内容指纹检测是否触发了 EnableTokenTailoring 裁剪，并按留存消息精确重建分段；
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

	// 若 failover / hedge 切换到了实际候选模型，按实际候选模型重新解析 ModelName 与 ContextWindow。
	if c.actualModel != nil {
		usage.ModelName = c.actualModel.Info().Name
		usage.ContextWindow = resolveContextWindow(c.inv, c.actualModel)
	}

	// 优先使用已冻结的不可变消息快照（actualMessages > observedMessages > req.Messages）。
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

// recomputeTailoredFromSlots 将裁剪后实际留存的消息与 beforeSlots 按全字段精确对齐：
// - 优先剥离公共前缀（如保留 System）和公共后缀（如 HeadOut 保留末尾最新轮次），
//   再在中间窗口按全字段（含 ToolCalls、参数、ReasoningContent 与 ContentParts 边界）LCS 精确匹配；
// - 无法精确匹配的留存消息直接基于实际留存内容重建槽位计数，确保被裁掉轮次不影响最终统计。
func (c *Collector) recomputeTailoredFromSlots(
	ctx context.Context,
	usage *model.ContextWindowUsage,
	surviving []model.Message,
) {
	counter := c.cfg.TokenCounter
	if counter == nil {
		counter = model.NewSimpleTokenCounter()
	}

	survivingHashes := make([]uint64, len(surviving))
	for i := range surviving {
		survivingHashes[i] = computeMessageHash(&surviving[i])
	}

	before := c.beforeSlots
	prefix := 0
	for prefix < len(before) && prefix < len(surviving) &&
		before[prefix].msgHash == survivingHashes[prefix] &&
		messagesEqual(&before[prefix].msg, &surviving[prefix]) {
		prefix++
	}
	suffix := 0
	for suffix < len(before)-prefix && suffix < len(surviving)-prefix {
		bi := len(before) - 1 - suffix
		si := len(surviving) - 1 - suffix
		if before[bi].msgHash != survivingHashes[si] || !messagesEqual(&before[bi].msg, &surviving[si]) {
			break
		}
		suffix++
	}

	survivingSlots := make([]msgSlot, 0, len(surviving))
	for i := 0; i < prefix; i++ {
		survivingSlots = append(survivingSlots, before[i])
	}

	midBefore := before[prefix : len(before)-suffix]
	midSurviving := surviving[prefix : len(surviving)-suffix]
	midHashes := survivingHashes[prefix : len(survivingHashes)-suffix]
	if len(midSurviving) > 0 {
		anchors := findExactMessageAnchors(midBefore, midSurviving, midHashes)
		anchorByA := make(map[int]int, len(anchors))
		for _, anc := range anchors {
			anchorByA[anc.a] = anc.b
		}
		for j := range midSurviving {
			if bi, ok := anchorByA[j]; ok {
				survivingSlots = append(survivingSlots, midBefore[bi])
				continue
			}
			m := midSurviving[j]
			tag := provenanceTag{
				category: model.ContextCategoryConversation,
				source:   "history",
				detail:   "tailored",
			}
			if m.Role == model.RoleSystem {
				tag = provenanceTag{
					category: model.ContextCategorySystemPrompt,
					source:   "system_message",
				}
			}
			survivingSlots = append(survivingSlots, newSlotFromMessage(m, tag))
		}
	}

	for i := len(before) - suffix; i < len(before); i++ {
		survivingSlots = append(survivingSlots, before[i])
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
	selectedExtMeta := SelectedExtensionToolMetadata(inv)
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
		// 来源解析优先级（按工具选定与变更记录确定性查表，零反射递归比较）：
		// 显式工具元数据 > 插件动态新增/替换 > 去重选定的扩展工具 > 外部工具 > 默认 function_tools。
		meta := tool.MetadataOf(t)
		if meta.Source == "" {
			if dynMeta, ok := c.dynamicToolMeta[name]; ok {
				meta = dynMeta
			} else if !c.clearedToolOrigins[name] {
				if extMeta, ok := selectedExtMeta[name]; ok {
					meta = extMeta
				} else if externalNames[name] {
					meta = tool.ToolMetadata{Source: tool.SourceExternal}
				}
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

// computeMessageHash 对单条消息的所有身份及可计数字段计算 64 位 FNV-1a 哈希。
func computeMessageHash(m *model.Message) uint64 {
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
			writeLen(1)
			writeStr(*p.Text)
		} else {
			writeLen(0)
		}
	}
	writeLen(len(m.ToolCalls))
	for j := range m.ToolCalls {
		tc := &m.ToolCalls[j]
		writeStr(tc.ID)
		writeStr(tc.Type)
		writeStr(tc.Function.Name)
		writeStr(tc.Function.Description)
		writeLen(len(tc.Function.Arguments))
		if len(tc.Function.Arguments) > 0 {
			_, _ = h.Write(tc.Function.Arguments)
		}
	}
	return h.Sum64()
}

// computeFingerprint 对整条消息序列计算 64 位 FNV-1a 内容指纹，用于精确检测任意字段或长度的裁剪。
func computeFingerprint(messages []model.Message) uint64 {
	h := fnv.New64a()
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(messages)))
	_, _ = h.Write(buf[:])
	for i := range messages {
		mh := computeMessageHash(&messages[i])
		binary.LittleEndian.PutUint64(buf[:], mh)
		_, _ = h.Write(buf[:])
	}
	return h.Sum64()
}

// messagesEqual 严格比较两条消息在所有身份及计数相关字段上是否完全一致
// （包含 ToolCalls、Arguments、ReasoningContent 及 ContentParts 边界）。
func messagesEqual(a, b *model.Message) bool {
	return a.Role == b.Role &&
		a.Content == b.Content &&
		a.ReasoningContent == b.ReasoningContent &&
		a.ToolID == b.ToolID &&
		a.ToolName == b.ToolName &&
		contentPartsEqual(a.ContentParts, b.ContentParts) &&
		toolCallsEqual(a.ToolCalls, b.ToolCalls)
}

func contentPartsEqual(a, b []model.ContentPart) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !contentPartEqual(&a[i], &b[i]) {
			return false
		}
	}
	return true
}

func contentPartEqual(a, b *model.ContentPart) bool {
	if a.Type != b.Type {
		return false
	}
	if (a.Text == nil) != (b.Text == nil) {
		return false
	}
	if a.Text != nil && *a.Text != *b.Text {
		return false
	}
	return (a.Image == nil) == (b.Image == nil) &&
		(a.Audio == nil) == (b.Audio == nil) &&
		(a.File == nil) == (b.File == nil)
}

func toolCallsEqual(a, b []model.ToolCall) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !toolCallEqual(&a[i], &b[i]) {
			return false
		}
	}
	return true
}

func toolCallEqual(a, b *model.ToolCall) bool {
	return a.ID == b.ID &&
		a.Type == b.Type &&
		a.Function.Name == b.Function.Name &&
		a.Function.Description == b.Function.Description &&
		string(a.Function.Arguments) == string(b.Function.Arguments)
}
