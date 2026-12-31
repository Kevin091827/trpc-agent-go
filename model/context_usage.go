//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package model

import (
	"context"
	"math"
	"sort"

	"trpc.group/trpc-go/trpc-agent-go/internal/jsonmap"
)

// ContextCategory 表示上下文窗口占用分布中的一级业务分类。
type ContextCategory string

const (
	// ContextCategorySystemPrompt 系统提示词：包含指令、身份、规划、工作区指引、时间及结构化输出提示等。
	ContextCategorySystemPrompt ContextCategory = "system_prompt"
	// ContextCategoryRules 规则与全局指令：包含 GlobalInstruction 及全局指令插件注入内容。
	ContextCategoryRules ContextCategory = "rules"
	// ContextCategoryToolDefinitions 工具定义：包含普通函数工具、知识库工具、工作区工具及外部工具的 JSON Schema。
	ContextCategoryToolDefinitions ContextCategory = "tool_definitions"
	// ContextCategorySkillsMCPPlugin Skills / MCP / Plugin：包含 Skills 概览、已加载 Skill 正文与文档、Skill 工具、MCP 工具以及插件/扩展注入内容与工具。
	ContextCategorySkillsMCPPlugin ContextCategory = "skills_mcp_plugin"
	// ContextCategorySubAgentDefinitions 子智能体定义：包含 transfer_to_agent 与 AgentTool 等子智能体调用 Schema。
	ContextCategorySubAgentDefinitions ContextCategory = "sub_agent_definitions"
	// ContextCategoryConversation 对话消息：包含历史消息、当前输入、会话摘要、预加载记忆、会话召回、Few-Shot 及临时注入消息。
	ContextCategoryConversation ContextCategory = "conversation_messages"
	// ContextCategoryProtocolOverhead 协议开销：在 CalibrationModeOverhead 模式下，表示模型真实 PromptTokens 与本地估算总和之间的差值。
	ContextCategoryProtocolOverhead ContextCategory = "protocol_overhead"
)

// CalibrationMode 控制本地分段估算值如何与模型返回的真实 Response.Usage.PromptTokens 对齐校准。
type CalibrationMode string

const (
	// CalibrationModeOverhead 保留各分段本地估算值，将 (PromptTokens - EstimatedTotal) 单独记录在 ProtocolOverheadTokens 中。
	CalibrationModeOverhead CalibrationMode = "overhead"
	// CalibrationModeProportional 按比例缩放所有分段，使校准后的整数 Token 之和严格等于 PromptTokens。
	CalibrationModeProportional CalibrationMode = "proportional"
)

// ContextUsagePhase 标识 ContextWindowUsage 快照的采集阶段。
const (
	// ContextUsagePhaseBeforeModel 调用模型前的估算快照阶段。
	ContextUsagePhaseBeforeModel = "before_model"
	// ContextUsagePhaseAfterModel 收到模型响应并完成真实 PromptTokens 校准后的快照阶段。
	ContextUsagePhaseAfterModel = "after_model"
)

// ContextUsageCallback 用于在每次 LLM 调用产出上下文窗口占用快照时接收回调通知。
type ContextUsageCallback func(ctx context.Context, usage *ContextWindowUsage)

// ContextWindowUsage 记录单次 LLM 调用的上下文窗口总览指标与分项用量分布。
type ContextWindowUsage struct {
	// ModelName 本次调用的模型名称。
	ModelName string `json:"model_name,omitempty"`
	// LLMCallIndex 当前 Invocation 内从 1 开始计数的 LLM 调用序号。
	LLMCallIndex int `json:"llm_call_index,omitempty"`
	// Phase 快照采集阶段（"before_model" 或 "after_model"）。
	Phase string `json:"phase"`
	// ContextWindow 当前模型解析出的上下文窗口上限（单位：Token）。
	ContextWindow int `json:"context_window"`
	// UsedTokens 对外统一的已用 Token 数：有真实 PromptTokens 时取 PromptTokens，否则取 EstimatedTotal。
	UsedTokens int `json:"used_tokens"`
	// UsageRatio 上下文窗口总占用比例（ContextWindow > 0 时为 UsedTokens / ContextWindow）。
	UsageRatio float64 `json:"usage_ratio"`
	// PromptTokens 模型接口真实返回的输入 Prompt Token 数。
	PromptTokens int `json:"prompt_tokens,omitempty"`
	// EstimatedTotal 本地估算的所有分段 Token 总和。
	EstimatedTotal int `json:"estimated_total"`
	// ProtocolOverheadTokens 当 PromptTokens > 0 时的差值（PromptTokens - EstimatedTotal）。
	ProtocolOverheadTokens int `json:"protocol_overhead_tokens,omitempty"`
	// CalibrationMode 当前快照采用的校准策略。
	CalibrationMode CalibrationMode `json:"calibration_mode,omitempty"`
	// Tailored 标识模型适配器内部是否触发了 EnableTokenTailoring 对请求消息进行裁剪。
	Tailored bool `json:"tailored,omitempty"`
	// Categories 按一级业务分类汇总后的 Token 用量与占比。
	Categories map[ContextCategory]CategoryUsage `json:"categories,omitempty"`
	// Segments 细粒度来源分段明细，可用于上下文膨胀诊断。
	Segments []ContextSegment `json:"segments,omitempty"`
}

// CategoryUsage 表示单个一级业务分类的汇总用量指标。
type CategoryUsage struct {
	// EstimatedTokens 该分类的本地估算 Token 数。
	EstimatedTokens int `json:"estimated_tokens"`
	// CalibratedTokens 校准后的 Token 数（overhead 模式下等于 EstimatedTokens，proportional 模式下为等比缩放值）。
	CalibratedTokens int `json:"calibrated_tokens,omitempty"`
	// WindowRatio 该分类有效 Token 数占模型上下文窗口上限的比例。
	WindowRatio float64 `json:"window_ratio"`
	// ShareRatio 该分类有效 Token 数占本次总已用 Token（UsedTokens）的比例。
	ShareRatio float64 `json:"share_ratio"`
}

// ContextSegment 表示上下文中的单个细粒度来源分段。
type ContextSegment struct {
	// Category 所属的一级业务分类。
	Category ContextCategory `json:"category"`
	// Source 细粒度来源标识（如 "instruction"、"global_instruction"、"skills_overview"、
	// "skills_loaded"、"mcp_tools"、"session_summary"、"preload_memory"、"history" 等）。
	Source string `json:"source"`
	// Detail 可选补充维度，如具体 Skill 名称、Plugin 名称或 MCP Server/ToolSet 名称。
	Detail string `json:"detail,omitempty"`
	// EstimatedTokens 该分段的本地估算 Token 数。
	EstimatedTokens int `json:"estimated_tokens"`
	// CalibratedTokens 与真实 PromptTokens 对齐校准后的 Token 数。
	CalibratedTokens int `json:"calibrated_tokens,omitempty"`
	// WindowRatio 该分段有效 Token 数占模型上下文窗口上限的比例。
	WindowRatio float64 `json:"window_ratio"`
}

// Clone 返回 ContextWindowUsage 的深拷贝，避免外部读取方修改内部状态。
func (u *ContextWindowUsage) Clone() *ContextWindowUsage {
	if u == nil {
		return nil
	}
	cp := *u
	if u.Categories != nil {
		cp.Categories = make(map[ContextCategory]CategoryUsage, len(u.Categories))
		for k, v := range u.Categories {
			cp.Categories[k] = v
		}
	}
	if u.Segments != nil {
		cp.Segments = make([]ContextSegment, len(u.Segments))
		copy(cp.Segments, u.Segments)
	}
	return &cp
}

// Recompute 基于 Segments、ContextWindow、PromptTokens 和 CalibrationMode 重新计算总览、校准值、分类汇总及占比。
func (u *ContextWindowUsage) Recompute() {
	if u == nil {
		return
	}
	if u.CalibrationMode == "" {
		u.CalibrationMode = CalibrationModeOverhead
	}

	estimatedTotal := 0
	for i := range u.Segments {
		if u.Segments[i].EstimatedTokens < 0 {
			u.Segments[i].EstimatedTokens = 0
		}
		estimatedTotal += u.Segments[i].EstimatedTokens
	}
	u.EstimatedTotal = estimatedTotal

	if u.PromptTokens > 0 {
		u.UsedTokens = u.PromptTokens
		u.ProtocolOverheadTokens = u.PromptTokens - estimatedTotal
	} else {
		u.UsedTokens = estimatedTotal
		u.ProtocolOverheadTokens = 0
	}

	if u.ContextWindow > 0 {
		u.UsageRatio = float64(u.UsedTokens) / float64(u.ContextWindow)
	} else {
		u.UsageRatio = 0
	}

	// 计算各分段校准后的 Token 数。
	if u.PromptTokens > 0 && u.CalibrationMode == CalibrationModeProportional && estimatedTotal > 0 {
		applyProportionalCalibration(u.Segments, u.PromptTokens, estimatedTotal)
	} else {
		for i := range u.Segments {
			u.Segments[i].CalibratedTokens = u.Segments[i].EstimatedTokens
		}
	}

	// 更新分段窗口占比，并按一级分类聚合。
	categories := make(map[ContextCategory]CategoryUsage)
	for i := range u.Segments {
		seg := &u.Segments[i]
		effective := seg.CalibratedTokens
		if u.ContextWindow > 0 {
			seg.WindowRatio = float64(effective) / float64(u.ContextWindow)
		} else {
			seg.WindowRatio = 0
		}
		cat := categories[seg.Category]
		cat.EstimatedTokens += seg.EstimatedTokens
		cat.CalibratedTokens += seg.CalibratedTokens
		categories[seg.Category] = cat
	}

	// 在 overhead 模式下，当真实 PromptTokens 已知且存在差值时，显式暴露 protocol_overhead 分类项。
	if u.PromptTokens > 0 && u.CalibrationMode == CalibrationModeOverhead && u.ProtocolOverheadTokens != 0 {
		categories[ContextCategoryProtocolOverhead] = CategoryUsage{
			EstimatedTokens:  0,
			CalibratedTokens: u.ProtocolOverheadTokens,
		}
	}

	for k, cat := range categories {
		effective := cat.CalibratedTokens
		if u.ContextWindow > 0 {
			cat.WindowRatio = float64(effective) / float64(u.ContextWindow)
		}
		if u.UsedTokens > 0 {
			cat.ShareRatio = float64(effective) / float64(u.UsedTokens)
		}
		categories[k] = cat
	}
	u.Categories = categories
}

// applyProportionalCalibration 使用最大余数法（Largest Remainder Method）按比例缩放各分段，
// 确保所有分段取整后的 CalibratedTokens 之和严格等于 targetTotal。
func applyProportionalCalibration(segments []ContextSegment, targetTotal, estimatedTotal int) {
	if len(segments) == 0 || estimatedTotal <= 0 {
		return
	}
	type remainderItem struct {
		idx int
		rem float64
	}
	scale := float64(targetTotal) / float64(estimatedTotal)
	remainders := make([]remainderItem, len(segments))
	assigned := 0
	for i := range segments {
		exact := float64(segments[i].EstimatedTokens) * scale
		floored := int(math.Floor(exact))
		segments[i].CalibratedTokens = floored
		assigned += floored
		remainders[i] = remainderItem{idx: i, rem: exact - float64(floored)}
	}
	leftover := targetTotal - assigned
	if leftover <= 0 {
		return
	}
	sort.SliceStable(remainders, func(i, j int) bool {
		return remainders[i].rem > remainders[j].rem
	})
	for i := 0; i < leftover && i < len(remainders); i++ {
		segments[remainders[i].idx].CalibratedTokens++
	}
}

type actualCallReporterKey struct{}

// WithActualCallReporter 在 ctx 中挂载回调，供 failover / hedge 等包装模型在候选模型实际成功响应时
// 上报该候选模型及其不可变请求快照（避免并发改写调用方原始 Request）。
func WithActualCallReporter(ctx context.Context, report func(Model, *Request)) context.Context {
	if ctx == nil || report == nil {
		return ctx
	}
	return context.WithValue(ctx, actualCallReporterKey{}, report)
}

// HasActualCallReporter 返回 ctx 中是否已挂载上游实际调用上报回调。
// 包装模型据此在未开启上下文用量统计时跳过隔离回调与快照分配，保持关闭态零额外开销。
func HasActualCallReporter(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	report, ok := ctx.Value(actualCallReporterKey{}).(func(Model, *Request))
	return ok && report != nil
}

// ReportActualCall 由包装模型在选定实际响应的候选模型后调用。
func ReportActualCall(ctx context.Context, m Model, req *Request) {
	if ctx == nil || m == nil {
		return
	}
	if report, ok := ctx.Value(actualCallReporterKey{}).(func(Model, *Request)); ok && report != nil {
		report(m, req)
	}
}

// CloneMessagesSnapshot 返回消息切片的不可变深拷贝（包含 ContentParts 文本/图片/音频/文件字节、
// ToolCalls 参数、Index 与 ExtraFields），供包装模型与快照采集冻结消息，避免跨协程数据竞争。
func CloneMessagesSnapshot(src []Message) []Message {
	if src == nil {
		return nil
	}
	if len(src) == 0 {
		return []Message{}
	}
	dst := make([]Message, len(src))
	for i := range src {
		dst[i] = src[i]
		if len(src[i].ContentParts) > 0 {
			parts := make([]ContentPart, len(src[i].ContentParts))
			for j := range src[i].ContentParts {
				p := src[i].ContentParts[j]
				if p.Text != nil {
					t := *p.Text
					p.Text = &t
				}
				if p.Image != nil {
					img := *p.Image
					if p.Image.Data != nil {
						img.Data = append([]byte(nil), p.Image.Data...)
					}
					p.Image = &img
				}
				if p.Audio != nil {
					aud := *p.Audio
					if p.Audio.Data != nil {
						aud.Data = append([]byte(nil), p.Audio.Data...)
					}
					p.Audio = &aud
				}
				if p.File != nil {
					file := *p.File
					if p.File.Data != nil {
						file.Data = append([]byte(nil), p.File.Data...)
					}
					p.File = &file
				}
				parts[j] = p
			}
			dst[i].ContentParts = parts
		}
		if len(src[i].ToolCalls) > 0 {
			tcs := make([]ToolCall, len(src[i].ToolCalls))
			for j := range src[i].ToolCalls {
				tc := src[i].ToolCalls[j]
				if tc.Function.Arguments != nil {
					tc.Function.Arguments = append([]byte(nil), tc.Function.Arguments...)
				}
				if tc.Index != nil {
					idx := *tc.Index
					tc.Index = &idx
				}
				if tc.ExtraFields != nil {
					tc.ExtraFields = jsonmap.Clone(tc.ExtraFields)
				}
				tcs[j] = tc
			}
			dst[i].ToolCalls = tcs
		}
	}
	return dst
}
