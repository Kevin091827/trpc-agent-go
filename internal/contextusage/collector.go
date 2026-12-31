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
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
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
// 约定：切片按 start 严格递增、互不重叠，且无缝覆盖整个非空字符串。
type textSpanInterval struct {
	tag   provenanceTag
	start int
	end   int
}

// ContentSegmentSpan 描述单次写入同一条消息中的多个连续子区间来源（如多份已加载 Skill 正文）。
type ContentSegmentSpan struct {
	Category model.ContextCategory
	Source   string
	Detail   string
	Start    int
	End      int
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

type collectorCheckpoint struct {
	entryLen  int
	liveSlots bool
	slots     []msgSlot
}

// Collector 用于在单次 LLM 调用步骤内收集各阶段的上下文增量贡献并生成最终统计快照。
type Collector struct {
	mu                 sync.Mutex
	cfg                agent.ContextUsageConfig
	inv                *agent.Invocation
	callIndex          int
	entries            []rawEntry
	liveSlots          bool
	slotsBound         bool
	slots              []msgSlot
	beforeSlots        []msgSlot
	checkpoints        []collectorCheckpoint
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

// SetActualCall 记录实际成功响应的候选模型及其不可变消息快照（用于 failover / hedge / 主动上报的 channel 模型）。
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

// HasActualMessages 返回是否已通过 ReportActualCall 冻结实际发送的消息快照。
// 消费端据此跳过对可变 llmRequest.Messages 的二次读取，避免与 channel 模型发送协程恢复切片并发竞争。
func (c *Collector) HasActualMessages() bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	ok := c.actualMessages != nil
	c.mu.Unlock()
	return ok
}

// CaptureObservedMessages 在收到首个有效模型响应分片当下保存不可变消息快照，
// 避免自定义 IterModel 在流结束后通过 defer 恢复 req.Messages 导致裁剪检测失效。
func (c *Collector) CaptureObservedMessages(messages []model.Message) {
	if c == nil || messages == nil {
		return
	}
	copied := model.CloneMessagesSnapshot(messages)
	c.mu.Lock()
	if c.actualMessages == nil {
		c.observedMessages = copied
	}
	c.mu.Unlock()
}

// Checkpoint 保存当前已记录的分段与槽位快照，配合 Restore 用于同步上下文压缩重建时精确回滚。
func (c *Collector) Checkpoint() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	cp := len(c.checkpoints)
	c.checkpoints = append(c.checkpoints, collectorCheckpoint{
		entryLen:  len(c.entries),
		liveSlots: c.liveSlots,
		slots:     cloneSlots(c.slots),
	})
	return cp
}

// Restore 将已记录的分段与槽位回滚到指定的 Checkpoint 位置，避免重建请求时重复累计。
func (c *Collector) Restore(cp int) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if cp < 0 || cp >= len(c.checkpoints) {
		return
	}
	saved := c.checkpoints[cp]
	c.checkpoints = c.checkpoints[:cp]
	if saved.entryLen <= len(c.entries) {
		c.entries = c.entries[:saved.entryLen]
	}
	c.liveSlots = saved.liveSlots
	c.slots = cloneSlots(saved.slots)
	c.slotsBound = saved.liveSlots
}

// =========================================================================
// 预处理阶段直写式槽位记录接口（按实际写入位置与偏移维护精确归属，不依赖事后子串反查）
// =========================================================================

// RecordInsertMessagesAt 在消息序列下标 idx 处插入一条或多条新消息并直接绑定来源。
func (c *Collector) RecordInsertMessagesAt(
	idx int,
	msgs []model.Message,
	cat model.ContextCategory,
	source, detail string,
) {
	if c == nil || len(msgs) == 0 {
		return
	}
	tag := provenanceTag{category: cat, source: source, detail: detail}
	inserted := make([]msgSlot, len(msgs))
	for i := range msgs {
		inserted[i] = newSlotFromMessage(msgs[i], tag)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 {
		idx = 0
	}
	if idx > len(c.slots) {
		idx = len(c.slots)
	}
	updated := make([]msgSlot, 0, len(c.slots)+len(inserted))
	updated = append(updated, c.slots[:idx]...)
	updated = append(updated, inserted...)
	updated = append(updated, c.slots[idx:]...)
	c.slots = updated
	c.liveSlots = true
	c.slotsBound = true
}

// RecordInsertMessageSegmentsAt 在下标 idx 处插入单条新消息，并按明确字节区间列表绑定其 Content 来源。
func (c *Collector) RecordInsertMessageSegmentsAt(
	idx int,
	msg model.Message,
	segs []ContentSegmentSpan,
) {
	if c == nil {
		return
	}
	var defaultTag provenanceTag
	if len(segs) > 0 {
		defaultTag = provenanceTag{category: segs[0].Category, source: segs[0].Source, detail: segs[0].Detail}
	} else {
		defaultTag = defaultTagForRole(msg.Role)
	}
	slot := newSlotFromMessage(msg, defaultTag)
	if len(segs) > 0 && len(slot.msg.Content) > 0 {
		spans := make([]textSpanInterval, 0, len(segs))
		for _, s := range segs {
			start, end := clampSpan(s.Start, s.End, len(slot.msg.Content))
			if end <= start {
				continue
			}
			spans = appendSpanMerged(spans, textSpanInterval{
				tag:   provenanceTag{category: s.Category, source: s.Source, detail: s.Detail},
				start: start,
				end:   end,
			})
		}
		slot.contentSpans = spans
		finalizeSlotCoverage(&slot)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 {
		idx = 0
	}
	if idx > len(c.slots) {
		idx = len(c.slots)
	}
	updated := make([]msgSlot, 0, len(c.slots)+1)
	updated = append(updated, c.slots[:idx]...)
	updated = append(updated, slot)
	updated = append(updated, c.slots[idx:]...)
	c.slots = updated
	c.liveSlots = true
	c.slotsBound = true
}

// RecordAppendMessages 在消息序列末尾追加一条或多条新消息并直接绑定来源。
func (c *Collector) RecordAppendMessages(
	msgs []model.Message,
	cat model.ContextCategory,
	source, detail string,
) {
	if c == nil || len(msgs) == 0 {
		return
	}
	tag := provenanceTag{category: cat, source: source, detail: detail}
	added := make([]msgSlot, len(msgs))
	for i := range msgs {
		added[i] = newSlotFromMessage(msgs[i], tag)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.slots = append(c.slots, added...)
	c.liveSlots = true
	c.slotsBound = true
}

// RecordPrependMessageContentAt 记录向已有消息 idx 的 Content 头部前插 addedBytes 字节，
// 自动将既有全部区间右移 addedBytes，彻底消除重复短句跨来源覆盖问题。
func (c *Collector) RecordPrependMessageContentAt(
	idx int,
	newMsg model.Message,
	addedBytes int,
	cat model.ContextCategory,
	source, detail string,
) {
	if c == nil || addedBytes <= 0 {
		return
	}
	tag := provenanceTag{category: cat, source: source, detail: detail}
	mc := cloneSingleMessage(newMsg)
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 || idx >= len(c.slots) {
		return
	}
	slot := &c.slots[idx]
	if addedBytes > len(mc.Content) {
		addedBytes = len(mc.Content)
	}
	shifted := make([]textSpanInterval, 0, len(slot.contentSpans)+1)
	shifted = appendSpanMerged(shifted, textSpanInterval{
		tag:   tag,
		start: 0,
		end:   addedBytes,
	})
	for _, sp := range slot.contentSpans {
		s, e := clampSpan(sp.start+addedBytes, sp.end+addedBytes, len(mc.Content))
		if e > s {
			shifted = appendSpanMerged(shifted, textSpanInterval{
				tag:   sp.tag,
				start: s,
				end:   e,
			})
		}
	}
	slot.msg = mc
	slot.msgHash = computeMessageHash(&slot.msg)
	slot.contentSpans = shifted
	finalizeSlotCoverage(slot)
	c.liveSlots = true
	c.slotsBound = true
}

// RecordAppendMessageContentAt 记录向已有消息 idx 的 Content 尾部追加文本（原有效前缀长度 prevLen），
// 保留 [0, prevLen) 内的全部旧区间，并将 [prevLen, len(newMsg.Content)) 精确归属给新来源。
func (c *Collector) RecordAppendMessageContentAt(
	idx int,
	newMsg model.Message,
	prevLen int,
	cat model.ContextCategory,
	source, detail string,
) {
	if c == nil {
		return
	}
	tag := provenanceTag{category: cat, source: source, detail: detail}
	mc := cloneSingleMessage(newMsg)
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 || idx >= len(c.slots) {
		return
	}
	slot := &c.slots[idx]
	if prevLen < 0 {
		prevLen = 0
	}
	if prevLen > len(mc.Content) {
		prevLen = len(mc.Content)
	}
	kept := make([]textSpanInterval, 0, len(slot.contentSpans)+1)
	for _, sp := range slot.contentSpans {
		s, e := clampSpan(sp.start, sp.end, prevLen)
		if e > s {
			kept = appendSpanMerged(kept, textSpanInterval{tag: sp.tag, start: s, end: e})
		}
	}
	if len(mc.Content) > prevLen {
		kept = appendSpanMerged(kept, textSpanInterval{
			tag:   tag,
			start: prevLen,
			end:   len(mc.Content),
		})
	}
	slot.msg = mc
	slot.msgHash = computeMessageHash(&slot.msg)
	slot.contentSpans = kept
	finalizeSlotCoverage(slot)
	c.liveSlots = true
	c.slotsBound = true
}

// RecordAppendMessageSegmentsAt 记录向已有消息 idx 的 Content 尾部一次性追加多段有独立归属的内容
// （如 SkillsRequestProcessor 追加多份已加载 Skill 正文）。
func (c *Collector) RecordAppendMessageSegmentsAt(
	idx int,
	newMsg model.Message,
	prevLen int,
	segs []ContentSegmentSpan,
) {
	if c == nil {
		return
	}
	mc := cloneSingleMessage(newMsg)
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 || idx >= len(c.slots) {
		return
	}
	slot := &c.slots[idx]
	if prevLen < 0 {
		prevLen = 0
	}
	if prevLen > len(mc.Content) {
		prevLen = len(mc.Content)
	}
	kept := make([]textSpanInterval, 0, len(slot.contentSpans)+len(segs))
	for _, sp := range slot.contentSpans {
		s, e := clampSpan(sp.start, sp.end, prevLen)
		if e > s {
			kept = appendSpanMerged(kept, textSpanInterval{tag: sp.tag, start: s, end: e})
		}
	}
	for _, s := range segs {
		start, end := clampSpan(s.Start, s.End, len(mc.Content))
		if end > start {
			kept = appendSpanMerged(kept, textSpanInterval{
				tag:   provenanceTag{category: s.Category, source: s.Source, detail: s.Detail},
				start: start,
				end:   end,
			})
		}
	}
	slot.msg = mc
	slot.msgHash = computeMessageHash(&slot.msg)
	slot.contentSpans = kept
	finalizeSlotCoverage(slot)
	c.liveSlots = true
	c.slotsBound = true
}

// RecordReplaceMessageContentAt 记录整体替换已有消息 idx 的 Content（例如 Skill 短结果 "loaded: <name>" 替换），
// 按精确下标更新，彻底避免多轮复用相同 ToolID（如 auto_call_0）导致的误配。
func (c *Collector) RecordReplaceMessageContentAt(
	idx int,
	newMsg model.Message,
	cat model.ContextCategory,
	source, detail string,
) {
	if c == nil {
		return
	}
	tag := provenanceTag{category: cat, source: source, detail: detail}
	mc := cloneSingleMessage(newMsg)
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 || idx >= len(c.slots) {
		return
	}
	slot := &c.slots[idx]
	slot.msg = mc
	slot.msgHash = computeMessageHash(&slot.msg)
	slot.defaultTag = tag
	if len(mc.Content) > 0 {
		slot.contentSpans = []textSpanInterval{{tag: tag, start: 0, end: len(mc.Content)}}
	} else {
		slot.contentSpans = nil
	}
	c.liveSlots = true
	c.slotsBound = true
}

// RecordRemoveMessageAt 记录从消息序列中移除下标 idx 处的消息。
func (c *Collector) RecordRemoveMessageAt(idx int) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if idx < 0 || idx >= len(c.slots) {
		return
	}
	c.slots = append(c.slots[:idx], c.slots[idx+1:]...)
	c.liveSlots = true
	c.slotsBound = true
}

// SyncMessagesAfterSanitize 在 preprocess 末尾（如 SanitizeMessagesWithTools 清理孤立工具调用后）
// 将实时槽位与最终预处理消息序列对齐，确保后续插件和回调看到的槽位与 req.Messages 严格 1 对 1。
func (c *Collector) SyncMessagesAfterSanitize(msgs []model.Message) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.liveSlots {
		return
	}
	if len(c.slots) == len(msgs) {
		allSame := true
		for i := range msgs {
			if c.slots[i].msgHash != computeMessageHash(&msgs[i]) || !messagesEqual(&c.slots[i].msg, &msgs[i]) {
				allSame = false
				break
			}
		}
		if allSame {
			return
		}
	}
	afterHashes := make([]uint64, len(msgs))
	for i := range msgs {
		afterHashes[i] = computeMessageHash(&msgs[i])
	}
	c.slots = alignAndEditSlots(c.slots, msgs, afterHashes, defaultTagForRole)
	c.slotsBound = true
}

func clampSpan(start, end, limit int) (int, int) {
	if start < 0 {
		start = 0
	}
	if end > limit {
		end = limit
	}
	if end < start {
		return start, start
	}
	return start, end
}

// =========================================================================
// 兼容型增量记录接口（供独立单元测试或自定义非位置感知处理器使用）
// =========================================================================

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

// RecordToolResultInjection 记录追加到既有工具返回消息中的增量文本。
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

// RecordToolResultReplacement 记录整体替换既有工具返回短结果的完整正文。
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

type toolSnapshot struct {
	tool      tool.Tool
	declBytes []byte
}

// RequestSnapshot 记录 BeforeModel 插件或回调执行前的不可变请求快照，用于精确计算增删改差量。
type RequestSnapshot struct {
	rawMsgs []model.Message
	hashes  []uint64
	tools   map[string]toolSnapshot
}

func marshalToolDeclaration(t tool.Tool) []byte {
	if t == nil {
		return nil
	}
	decl := t.Declaration()
	if decl == nil {
		return nil
	}
	raw, err := json.Marshal(decl)
	if err != nil {
		return nil
	}
	return raw
}

// SnapshotRequest 在插件或 BeforeModel 回调执行前采集不可变请求快照（含全量可计数字段、工具引用及声明快照）。
func SnapshotRequest(req *model.Request) RequestSnapshot {
	if req == nil {
		return RequestSnapshot{}
	}
	raw := model.CloneMessagesSnapshot(req.Messages)
	hashes := make([]uint64, len(raw))
	for i := range raw {
		hashes[i] = computeMessageHash(&raw[i])
	}
	var tools map[string]toolSnapshot
	if len(req.Tools) > 0 {
		tools = make(map[string]toolSnapshot, len(req.Tools))
		for name, t := range req.Tools {
			tools[name] = toolSnapshot{
				tool:      t,
				declBytes: marshalToolDeclaration(t),
			}
		}
	}
	return RequestSnapshot{
		rawMsgs: raw,
		hashes:  hashes,
		tools:   tools,
	}
}

// sameToolSnapshot 以浅层值标识 + 声明快照对照比较工具是否被替换：
// 绝不调用 reflect.DeepEqual，绝不解引用指针或遍历 map/slice，避免读取业务私有共享状态产生竞态；
// 同时通过声明快照识别同一闭包工厂生成的不同工具实例。
func sameToolSnapshot(prev toolSnapshot, curr tool.Tool) bool {
	if !sameToolInstance(prev.tool, curr) {
		return false
	}
	if prev.tool == nil || curr == nil {
		return true
	}
	// 当浅层标识相同但工具包含 func 字段（同闭包工厂代码地址相同）或声明变化时，比对声明快照。
	currDecl := marshalToolDeclaration(curr)
	return bytes.Equal(prev.declBytes, currDecl)
}

// sameToolInstance 以浅层值标识比较两个工具实例是否相同：
// 绝不解引用指针、遍历 map/slice 元素或读取业务私有共享状态。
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

// bindPreprocessSlotsLocked 仅在未采用直写槽位接口（例如独立单元测试直接调用 RecordText/RecordMessages）
// 时，将 entries 绑定到对应消息槽位。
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

	replacedToolIDs := make(map[string]bool)
	for _, e := range c.entries {
		if e.kind == entryKindToolResultReplacement && e.toolID != "" {
			replacedToolIDs[e.toolID] = true
		}
	}

	// Pass 1：绑定完整消息条目。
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
			if m.Role == model.RoleTool && m.ToolID != "" && replacedToolIDs[m.ToolID] {
				continue
			}
			if len(m.Content) == 0 || len(slot.msg.Content) == 0 {
				continue
			}
			if slot.msg.Content == m.Content {
				slot.contentSpans = []textSpanInterval{{tag: tag, start: 0, end: len(slot.msg.Content)}}
			} else if m.Role == model.RoleUser && strings.HasSuffix(slot.msg.Content, m.Content) {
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

	// Pass 2：绑定 ToolResultReplacement 与 ToolResultInjection。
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

	// Pass 3：绑定文本注入条目（优先按长文本降序避免短句吞并包含相同短句的长段落）。
	type indexedTextEntry struct {
		idx   int
		entry rawEntry
	}
	var textEntries []indexedTextEntry
	for idx, e := range c.entries {
		if e.kind == entryKindText {
			textEntries = append(textEntries, indexedTextEntry{idx: idx, entry: e})
		}
	}
	sort.SliceStable(textEntries, func(i, j int) bool {
		return len(textEntries[i].entry.text) > len(textEntries[j].entry.text)
	})
	for _, te := range textEntries {
		e := te.entry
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
	for i := range slots {
		if used[i] {
			continue
		}
		if slots[i].msgHash == mHash && messagesEqual(&slots[i].msg, m) {
			return i
		}
	}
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
	// 从后向前优先匹配最近一轮工具返回消息，与 SkillsToolResultRequestProcessor 的 lastSkillToolMsgIndex 语义一致。
	if toolID != "" {
		for i := len(slots) - 1; i >= 0; i-- {
			if slots[i].msg.Role == model.RoleTool && slots[i].msg.ToolID == toolID {
				return i
			}
		}
	}
	for i := len(slots) - 1; i >= 0; i-- {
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

	// 1. 追踪插件或 BeforeModel 回调对 req.Tools 的新增、替换与删除（浅层标识 + 声明快照对照）。
	c.recordToolMapDeltaLocked(pluginName, before.tools, req.Tools)

	// 若槽位长度与 before 快照不一致（例如外部自定义处理器直接修改了 req.Messages），按对齐方式同步到 before。
	if len(c.slots) != len(before.rawMsgs) {
		if c.liveSlots {
			c.slots = alignAndEditSlots(c.slots, before.rawMsgs, before.hashes, defaultTagForRole)
		} else {
			c.slotsBound = false
			c.bindPreprocessSlotsLocked(before.rawMsgs)
		}
	}

	afterMsgs := req.Messages
	afterHashes := make([]uint64, len(afterMsgs))
	for i := range afterMsgs {
		afterHashes[i] = computeMessageHash(&afterMsgs[i])
	}

	// 2. 精确剥离公共前缀与公共后缀（含 Content、ReasoningContent、ContentParts、媒体与 ToolCalls 全字段）。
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

	// 3. 在中间差异区间先通过 LCS 锁定所有未变化消息锚点，再在相邻锚点子区间内配对编辑、新增与删除。
	newMidSlots := alignAndEditSlots(beforeSlotsMid, afterMsgsMid, afterHashesMid, editTagForRole)

	updated := make([]msgSlot, 0, prefix+len(newMidSlots)+suffix)
	updated = append(updated, c.slots[:prefix]...)
	updated = append(updated, newMidSlots...)
	updated = append(updated, c.slots[len(c.slots)-suffix:]...)
	c.slots = updated
}

func (c *Collector) recordToolMapDeltaLocked(
	pluginName string,
	beforeTools map[string]toolSnapshot,
	afterTools map[string]tool.Tool,
) {
	if pluginName != "" {
		for name, t := range afterTools {
			prev, existed := beforeTools[name]
			if !existed || !sameToolSnapshot(prev, t) {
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

	for name, t := range afterTools {
		prev, existed := beforeTools[name]
		if !existed || !sameToolSnapshot(prev, t) {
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
	if m*n > 100000 {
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
// 大窗口退化分支支持双侧前瞻跳过（避免卡在被删除的旧消息上导致后续全量误归）。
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
	if m*n <= 100000 {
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
		// 超大窗口使用双侧有界前瞻：允许跳过两侧被删除或新增的失配消息，按距离惩罚 + 文本相似度择优配对。
		const lookahead = 16
		i, j := 0, 0
		for i < m && j < n {
			if canPairMessage(&bSlots[i].msg, &aMsgs[j]) {
				pairs = append(pairs, indexPair{b: i, a: j})
				i++
				j++
				continue
			}
			bestBi, bestAj := -1, -1
			bestRank := -1
			maxDi := min(lookahead, m-i)
			maxDj := min(lookahead, n-j)
			for di := 0; di < maxDi; di++ {
				for dj := 0; dj < maxDj; dj++ {
					if di == 0 && dj == 0 {
						continue
					}
					if !canPairMessage(&bSlots[i+di].msg, &aMsgs[j+dj]) {
						continue
					}
					// 优先跳过步数少且内容高度重合的配对。
					rank := messagePairScore(&bSlots[i+di].msg, &aMsgs[j+dj])*4 - (di+dj)*3
					if bestBi < 0 || rank > bestRank {
						bestBi, bestAj = i+di, j+dj
						bestRank = rank
					}
				}
			}
			if bestBi >= 0 {
				pairs = append(pairs, indexPair{b: bestBi, a: bestAj})
				i = bestBi + 1
				j = bestAj + 1
			} else if m-i >= n-j {
				i++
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

// applyMessageEdit 独立更新配对消息槽位的四个可计数字段，互不干扰。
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

// applyContentPartsEdit 两阶段配对：
// Pass 1 全局锁定所有完全未改动的相等块（防止前后同时插入文本块时盗用原有块）；
// Pass 2 仅在剩余未匹配项之间按类型与文本相似度执行原地编辑，其余归为新增。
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

	// Pass 1：全局锁定中间窗口内所有完全相等的 ContentPart。
	usedB := make([]bool, len(bMid))
	exactMatchA := make([]int, len(aMid))
	for j := range exactMatchA {
		exactMatchA[j] = -1
	}
	for j := range aMid {
		for i := range bMid {
			if !usedB[i] && contentPartEqual(&bMid[i], &aMid[j]) {
				usedB[i] = true
				exactMatchA[j] = i
				break
			}
		}
	}

	// Pass 2：为未精确匹配的项在剩余旧块中按最大相似度配对编辑（支持文本块区间编辑与图片 Detail 变更）。
	for j := range aMid {
		if bi := exactMatchA[j]; bi >= 0 {
			out = append(out, clonePartAttr(bAttrsMid[bi]))
			continue
		}
		ap := aMid[j]
		if ap.Text != nil {
			matchedText := -1
			bestOverlap := -1
			for i := range bMid {
				if !usedB[i] && bMid[i].Type == ap.Type && bMid[i].Text != nil {
					if ov := sharedEdgeBytes(*bMid[i].Text, *ap.Text); ov > bestOverlap {
						bestOverlap = ov
						matchedText = i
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
		} else if ap.Image != nil {
			// 若图片源（URL 与 Data）相同、仅修改 Detail/Format，则保留原图片归属。
			matchedImg := -1
			for i := range bMid {
				if !usedB[i] && bMid[i].Type == ap.Type && bMid[i].Image != nil &&
					bMid[i].Image.URL == ap.Image.URL &&
					bytes.Equal(bMid[i].Image.Data, ap.Image.Data) {
					matchedImg = i
					break
				}
			}
			if matchedImg >= 0 {
				usedB[matchedImg] = true
				out = append(out, clonePartAttr(bAttrsMid[matchedImg]))
				continue
			}
		}
		out = append(out, newPartAttr(ap))
	}

	for i := len(beforeAttrs) - suffix; i < len(beforeAttrs); i++ {
		out = append(out, clonePartAttr(beforeAttrs[i]))
	}
	return out
}

// applyToolCallsEdit 两阶段配对：
// Pass 1 全局优先锁定完全相等项及相同非空 ID 项（防止前插新 ToolCall 盗用既有 ToolCall）；
// Pass 2 仅对无 ID 的剩余项按位置配对，其余全部作为新增处理。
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
	matchedB := make([]int, len(afterTCs))
	for j := range matchedB {
		matchedB[j] = -1
	}

	// Pass 1a：全局锁定完全相等的 ToolCall。
	for j := range afterTCs {
		for i := range beforeTCs {
			if !usedB[i] && toolCallEqual(&beforeTCs[i], &afterTCs[j]) {
				usedB[i] = true
				matchedB[j] = i
				break
			}
		}
	}
	// Pass 1b：全局锁定相同非空 ID 的 ToolCall（用于原地修改参数或字段）。
	for j := range afterTCs {
		if matchedB[j] >= 0 || afterTCs[j].ID == "" {
			continue
		}
		for i := range beforeTCs {
			if !usedB[i] && beforeTCs[i].ID == afterTCs[j].ID {
				usedB[i] = true
				matchedB[j] = i
				break
			}
		}
	}
	// Pass 2：对双方均无 ID 的剩余项按同名/位置回退配对。
	for j := range afterTCs {
		if matchedB[j] >= 0 || afterTCs[j].ID != "" {
			continue
		}
		if j < len(beforeTCs) && !usedB[j] && beforeTCs[j].ID == "" {
			usedB[j] = true
			matchedB[j] = j
		}
	}

	out := make([]toolCallAttribution, 0, len(afterTCs))
	for j := range afterTCs {
		atc := afterTCs[j]
		bi := matchedB[j]
		if bi < 0 {
			out = append(out, newTCAttr(atc))
			continue
		}
		btc := beforeTCs[bi]
		if toolCallEqual(&btc, &atc) {
			out = append(out, cloneToolCallAttr(beforeAttrs[bi]))
			continue
		}
		attr := cloneToolCallAttr(beforeAttrs[bi])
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

// diffByteRange 按完整 UTF-8 rune 边界计算 before -> after 的最小外层差异区间：
// before[editStart:editEnd] 变为 after[editStart:editStart+insLen]。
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

// stringEditOp 表示递归锚点拆分后的一组互不重叠的替换操作（坐标均相对原字符串 before 与目标字符串 after）。
type stringEditOp struct {
	bStart int
	bEnd   int
	aStart int
	aEnd   int
}

// findLongestCommonAnchor 在 (bSub, aSub) 内以 O(N+M) 种子扩展法查找最长的公共不变锚点子串（对齐 UTF-8 rune 边界），
// 用于在同一次回调多点脱敏或前后同时包裹修改时，完整保留中间未改动文本的原始来源。
func findLongestCommonAnchor(bSub, aSub string) (bOff, aOff, length int) {
	if len(bSub) == 0 || len(aSub) == 0 {
		return 0, 0, 0
	}
	// 优先检查整段子串完全保留的快速路径（覆盖单次回调同时前插与后追加）。
	if len(bSub) <= len(aSub) {
		if idx := strings.Index(aSub, bSub); idx >= 0 {
			return 0, idx, len(bSub)
		}
	}

	minAnchor := 4
	if len(bSub) < minAnchor || len(aSub) < minAnchor {
		return 0, 0, 0
	}

	seedLen := 8
	if len(bSub) < seedLen || len(aSub) < seedLen {
		seedLen = 4
	}
	step := 1
	if len(bSub) > 8192 {
		step = len(bSub) / 4096
	}

	const maxPositionsPerSeed = 8
	index := make(map[string][]int, min(len(bSub)/step+1, 4096))
	for i := 0; i+seedLen <= len(bSub); i += step {
		key := bSub[i : i+seedLen]
		posList := index[key]
		if len(posList) > 0 && i-posList[len(posList)-1] < seedLen {
			continue
		}
		if len(posList) < maxPositionsPerSeed {
			index[key] = append(posList, i)
		}
	}

	bestB, bestA, bestLen := 0, 0, 0
	for j := 0; j+seedLen <= len(aSub); {
		key := aSub[j : j+seedLen]
		posList, ok := index[key]
		if !ok {
			j++
			continue
		}
		localBestEndA := j + 1
		for _, bi := range posList {
			// 向左扩展，保证不切碎多字节 UTF-8 rune。
			ls, la := bi, j
			for ls > 0 && la > 0 && bSub[ls-1] == aSub[la-1] {
				ls--
				la--
			}
			for ls < bi && !utf8.RuneStart(bSub[ls]) {
				ls++
				la++
			}
			// 向右扩展，保证落在完整 rune 边界。
			rs, ra := bi+seedLen, j+seedLen
			for rs < len(bSub) && ra < len(aSub) && bSub[rs] == aSub[ra] {
				rs++
				ra++
			}
			for rs > ls && rs < len(bSub) && !utf8.RuneStart(bSub[rs]) {
				rs--
				ra--
			}
			curLen := rs - ls
			if curLen > bestLen {
				bestB, bestA, bestLen = ls, la, curLen
			}
			if ra > localBestEndA {
				localBestEndA = ra
			}
		}
		if localBestEndA > j+seedLen {
			j = localBestEndA
		} else {
			j++
		}
	}
	if bestLen < minAnchor {
		return 0, 0, 0
	}
	return bestB, bestA, bestLen
}

func collectDisjointEditOps(
	before, after string,
	bBase, bEnd, aBase, aEnd int,
	depth int,
	out *[]stringEditOp,
) {
	bSub := before[bBase:bEnd]
	aSub := after[aBase:aEnd]
	if bSub == aSub {
		return
	}
	editStart, editEnd, insLen := diffByteRange(bSub, aSub)
	ebStart := bBase + editStart
	ebEnd := bBase + editEnd
	eaStart := aBase + editStart
	eaEnd := eaStart + insLen

	if depth > 0 && ebEnd > ebStart && eaEnd > eaStart {
		if bOff, aOff, ancLen := findLongestCommonAnchor(before[ebStart:ebEnd], after[eaStart:eaEnd]); ancLen > 0 {
			collectDisjointEditOps(before, after, ebStart, ebStart+bOff, eaStart, eaStart+aOff, depth-1, out)
			collectDisjointEditOps(before, after, ebStart+bOff+ancLen, ebEnd, eaStart+aOff+ancLen, eaEnd, depth-1, out)
			return
		}
	}

	*out = append(*out, stringEditOp{
		bStart: ebStart,
		bEnd:   ebEnd,
		aStart: eaStart,
		aEnd:   eaEnd,
	})
}

// applyStringEdit 将 before -> after 的单点或多点非连续文本编辑按精确字节区间映射到 spans 上：
//   - 与任意删除区间重叠的旧区间按交集裁剪（支持跨多来源删除与重复文本按实际位置删除）；
//   - 多次脱敏或前后包裹修改时通过最长公共不变锚点完整保留中间未改动文本的原始来源；
//   - 新增片段归属 editTag，未改动区间精确映射到目标字符串的对应字节坐标。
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

	var ops []stringEditOp
	collectDisjointEditOps(before, after, 0, len(before), 0, len(after), 16, &ops)
	if len(ops) == 0 {
		return spans
	}

	out := make([]textSpanInterval, 0, len(spans)+len(ops)*2)
	emitUnchanged := func(bFrom, bTo, aFrom int) {
		if bTo <= bFrom {
			return
		}
		shift := aFrom - bFrom
		for _, sp := range spans {
			if sp.end <= bFrom {
				continue
			}
			if sp.start >= bTo {
				break
			}
			s := max(sp.start, bFrom)
			e := min(sp.end, bTo)
			if e > s {
				out = appendSpanMerged(out, textSpanInterval{
					tag:   sp.tag,
					start: s + shift,
					end:   e + shift,
				})
			}
		}
	}

	prevB, prevA := 0, 0
	for _, op := range ops {
		emitUnchanged(prevB, op.bStart, prevA)
		if op.aEnd > op.aStart {
			out = appendSpanMerged(out, textSpanInterval{
				tag:   editTag,
				start: op.aStart,
				end:   op.aEnd,
			})
		}
		prevB = op.bEnd
		prevA = op.aEnd
	}
	emitUnchanged(prevB, len(before), prevA)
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

func groupTextSpansByTag(full string, spans []textSpanInterval) []tagTextGroup {
	if len(full) == 0 || len(spans) == 0 {
		return nil
	}
	order := make([]provenanceTag, 0, len(spans))
	builders := make(map[provenanceTag]*strings.Builder, len(spans))
	for _, sp := range spans {
		s, e := clampSpan(sp.start, sp.end, len(full))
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
		if tag, ok := singleTagOfSlot(slot); ok {
			if t, err := counter.CountTokens(ctx, slot.msg); err == nil && t > 0 {
				addSeg(tag, t)
			}
			continue
		}

		for _, grp := range groupTextSpansByTag(slot.msg.Content, slot.contentSpans) {
			if t, err := counter.CountTokens(ctx, model.Message{
				Role:    slot.msg.Role,
				Content: grp.text,
			}); err == nil && t > 0 {
				addSeg(grp.tag, t)
			}
		}

		for _, grp := range groupTextSpansByTag(slot.msg.ReasoningContent, slot.reasoningSpans) {
			if t, err := counter.CountTokens(ctx, model.Message{
				Role:             slot.msg.Role,
				ReasoningContent: grp.text,
			}); err == nil && t > 0 {
				addSeg(grp.tag, t)
			}
		}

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
	} else if c.liveSlots && len(c.slots) != len(req.Messages) {
		afterHashes := make([]uint64, len(req.Messages))
		for i := range req.Messages {
			afterHashes[i] = computeMessageHash(&req.Messages[i])
		}
		c.slots = alignAndEditSlots(c.slots, req.Messages, afterHashes, defaultTagForRole)
	}

	contextWindow := resolveContextWindow(inv, callModel)
	modelName := ""
	if callModel != nil {
		modelName = callModel.Info().Name
	}

	segments := countSlotSpans(ctx, counter, c.slots)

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
// 1. 若 failover / hedge / channel 模型上报了实际获胜候选与冻结消息快照，采用该候选窗口与消息；
// 2. 通过全字段指纹检测变化并区分“纯重排（如 OpenAI 缓存优化将 System 前移）”与“真实裁剪”，
//    纯重排保留全部原始来源且不误置 Tailored=true；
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

	if c.actualModel != nil {
		usage.ModelName = c.actualModel.Info().Name
		usage.ContextWindow = resolveContextWindow(c.inv, c.actualModel)
	}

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
			c.reconcileFinalMessages(ctx, usage, effectiveMsgs)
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

// reconcileFinalMessages 将实际发送给模型的最终消息序列与 beforeSlots 做三阶段精确对齐：
// 1. 公共前缀 + 公共后缀 + 中段保序 LCS 精确匹配；
// 2. 对未在保序匹配中命中的消息执行全字段、按出现次数的 1 对 1 集合匹配（处理 OpenAI 缓存优化将 System 前移）；
// 3. 若前后消息集合完全一致（仅发生顺序重排），保持 Tailored=false 且完整保留原始来源；
//    否则设置 Tailored=true 并按实际留存消息重建分段。
func (c *Collector) reconcileFinalMessages(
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
	usedBefore := make([]bool, len(before))
	matchedBeforeForS := make([]int, len(surviving))
	for i := range matchedBeforeForS {
		matchedBeforeForS[i] = -1
	}

	// 1a. 公共前缀精确匹配。
	prefix := 0
	for prefix < len(before) && prefix < len(surviving) &&
		before[prefix].msgHash == survivingHashes[prefix] &&
		messagesEqual(&before[prefix].msg, &surviving[prefix]) {
		usedBefore[prefix] = true
		matchedBeforeForS[prefix] = prefix
		prefix++
	}

	// 1b. 公共后缀精确匹配。
	suffix := 0
	for suffix < len(before)-prefix && suffix < len(surviving)-prefix {
		bi := len(before) - 1 - suffix
		si := len(surviving) - 1 - suffix
		if before[bi].msgHash != survivingHashes[si] || !messagesEqual(&before[bi].msg, &surviving[si]) {
			break
		}
		usedBefore[bi] = true
		matchedBeforeForS[si] = bi
		suffix++
	}

	// 1c. 中段保序 LCS 精确匹配。
	midBefore := before[prefix : len(before)-suffix]
	midSurviving := surviving[prefix : len(surviving)-suffix]
	midHashes := survivingHashes[prefix : len(survivingHashes)-suffix]
	if len(midBefore) > 0 && len(midSurviving) > 0 {
		anchors := findExactMessageAnchors(midBefore, midSurviving, midHashes)
		for _, anc := range anchors {
			bi := prefix + anc.b
			si := prefix + anc.a
			usedBefore[bi] = true
			matchedBeforeForS[si] = bi
		}
	}

	// 2. 顺序无关的 1 对 1 全字段集合匹配（覆盖 OpenAI optimizeMessagesForCache 将后置 System 前移）。
	unusedBuckets := make(map[uint64][]int)
	for bi := range before {
		if !usedBefore[bi] {
			unusedBuckets[before[bi].msgHash] = append(unusedBuckets[before[bi].msgHash], bi)
		}
	}
	if len(unusedBuckets) > 0 {
		for si := range surviving {
			if matchedBeforeForS[si] >= 0 {
				continue
			}
			candidates := unusedBuckets[survivingHashes[si]]
			for _, bi := range candidates {
				if !usedBefore[bi] && messagesEqual(&before[bi].msg, &surviving[si]) {
					usedBefore[bi] = true
					matchedBeforeForS[si] = bi
					break
				}
			}
		}
	}

	// 3. 判断是否纯重排（全部消息 1 对 1 命中且无增删修改）。
	allMatched := len(surviving) == len(before)
	if allMatched {
		for si := range matchedBeforeForS {
			if matchedBeforeForS[si] < 0 {
				allMatched = false
				break
			}
		}
	}
	if allMatched {
		// 仅消息顺序重排（如缓存优化），未发生 Token 裁剪，保留原全部分段且不置 Tailored。
		return
	}

	usage.Tailored = true
	survivingSlots := make([]msgSlot, 0, len(surviving))
	for si := range surviving {
		if bi := matchedBeforeForS[si]; bi >= 0 {
			survivingSlots = append(survivingSlots, before[bi])
			continue
		}
		m := surviving[si]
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

	rebuilt := countSlotSpans(ctx, counter, survivingSlots)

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

// computeMessageHash 对单条消息的所有身份、媒体与可计数字段计算 64 位 FNV-1a 哈希。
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
	writeBytes := func(b []byte) {
		writeLen(len(b))
		if len(b) > 0 {
			_, _ = h.Write(b)
		}
	}

	writeStr(string(m.Role))
	writeStr(m.Content)
	writeStr(m.ReasoningContent)
	writeStr(m.ReasoningSignature)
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
		if p.Image != nil {
			writeLen(1)
			writeStr(p.Image.URL)
			writeStr(p.Image.Detail)
			writeStr(p.Image.Format)
			writeBytes(p.Image.Data)
		} else {
			writeLen(0)
		}
		if p.Audio != nil {
			writeLen(1)
			writeStr(p.Audio.Format)
			writeBytes(p.Audio.Data)
		} else {
			writeLen(0)
		}
		if p.File != nil {
			writeLen(1)
			writeStr(p.File.Name)
			writeStr(p.File.URL)
			writeStr(p.File.FileID)
			writeStr(p.File.MimeType)
			writeBytes(p.File.Data)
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
		if tc.Function.Strict {
			writeLen(1)
		} else {
			writeLen(0)
		}
		writeBytes(tc.Function.Arguments)
		if len(tc.ExtraFields) > 0 {
			writeLen(1)
			if raw, err := json.Marshal(tc.ExtraFields); err == nil {
				writeBytes(raw)
			}
		} else {
			writeLen(0)
		}
	}
	return h.Sum64()
}

// computeFingerprint 对整条消息序列计算 64 位 FNV-1a 内容指纹。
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

// messagesEqual 严格比较两条消息在所有身份、媒体及可计数字段上是否完全一致。
func messagesEqual(a, b *model.Message) bool {
	return a.Role == b.Role &&
		a.Content == b.Content &&
		a.ReasoningContent == b.ReasoningContent &&
		a.ReasoningSignature == b.ReasoningSignature &&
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
	if (a.Image == nil) != (b.Image == nil) {
		return false
	}
	if a.Image != nil {
		if a.Image.URL != b.Image.URL ||
			a.Image.Detail != b.Image.Detail ||
			a.Image.Format != b.Image.Format ||
			!bytes.Equal(a.Image.Data, b.Image.Data) {
			return false
		}
	}
	if (a.Audio == nil) != (b.Audio == nil) {
		return false
	}
	if a.Audio != nil {
		if a.Audio.Format != b.Audio.Format || !bytes.Equal(a.Audio.Data, b.Audio.Data) {
			return false
		}
	}
	if (a.File == nil) != (b.File == nil) {
		return false
	}
	if a.File != nil {
		if a.File.Name != b.File.Name ||
			a.File.URL != b.File.URL ||
			a.File.FileID != b.File.FileID ||
			a.File.MimeType != b.File.MimeType ||
			!bytes.Equal(a.File.Data, b.File.Data) {
			return false
		}
	}
	return true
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
	if a.ID != b.ID ||
		a.Type != b.Type ||
		a.Function.Name != b.Function.Name ||
		a.Function.Description != b.Function.Description ||
		a.Function.Strict != b.Function.Strict ||
		!bytes.Equal(a.Function.Arguments, b.Function.Arguments) {
		return false
	}
	return extraFieldsEqual(a.ExtraFields, b.ExtraFields)
}

func extraFieldsEqual(a, b map[string]any) bool {
	if len(a) == 0 && len(b) == 0 {
		return true
	}
	if len(a) != len(b) {
		return false
	}
	ra, errA := json.Marshal(a)
	rb, errB := json.Marshal(b)
	if errA == nil && errB == nil {
		return bytes.Equal(ra, rb)
	}
	return reflect.DeepEqual(a, b)
}
