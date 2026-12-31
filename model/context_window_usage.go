//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package model

import "trpc.group/trpc-go/trpc-agent-go/tool"

// ContextUsageSource identifies the source of [ContextWindowUsage.UsedTokens].
type ContextUsageSource string

const (
	// ContextUsageSourceReported uses the model's input token counts.
	ContextUsageSourceReported ContextUsageSource = "reported"
	// ContextUsageSourceEstimated uses the local request estimate.
	ContextUsageSourceEstimated ContextUsageSource = "estimated"
	// ContextUsageSourceUnknown means neither count was available.
	ContextUsageSourceUnknown ContextUsageSource = "unknown"
)

// ContextWindowUsage describes the input of one model call. It excludes
// completion tokens and contains no request messages or tool schemas.
type ContextWindowUsage struct {
	// InvocationID identifies the agent invocation that made the call.
	InvocationID string
	// AgentName identifies the calling agent.
	AgentName string
	// CallIndex is the one-based call number within this invocation.
	CallIndex int
	// ModelName is the selected model's name, before any internal routing.
	ModelName string
	// ContextWindow is the input and output token limit, or zero if unknown.
	ContextWindow int
	// Estimate is computed after BeforeModel and before any adapter-side
	// tailoring. It is nil if estimation failed. Its parts remain estimates
	// even when Source is ContextUsageSourceReported.
	Estimate *RequestTokenEstimate
	// PromptTokens is the model's original prompt count, or zero if absent.
	// Streams use the last positive input count from a non-partial response,
	// falling back to the last positive count from a partial response.
	PromptTokens int
	// UsedTokens includes cache reads and writes when the model explicitly
	// excludes them from PromptTokens. It falls back to Estimate.TotalTokens()
	// when no positive input count is reported, or zero if both are missing.
	UsedTokens int
	// Source distinguishes a reported count from an estimate or missing data.
	Source ContextUsageSource
}

// UsageRatio returns UsedTokens divided by ContextWindow, or zero for an
// unknown window. Ratios above one are preserved for oversized requests.
func (u ContextWindowUsage) UsageRatio() float64 {
	return u.windowRatio(u.UsedTokens)
}

func (u ContextWindowUsage) windowRatio(tokens int) float64 {
	if u.ContextWindow <= 0 {
		return 0
	}
	return float64(tokens) / float64(u.ContextWindow)
}

// EstimationDelta returns reported input tokens minus the local estimate.
// A positive value indicates an underestimate. The second result is false
// when either count is unavailable.
func (u ContextWindowUsage) EstimationDelta() (int, bool) {
	if u.Source != ContextUsageSourceReported || u.Estimate == nil {
		return 0, false
	}
	return u.UsedTokens - u.Estimate.TotalTokens(), true
}

// ToolDeclarationUsage describes one category of tool declarations.
// Tool calls and results in message history are excluded.
type ToolDeclarationUsage struct {
	// Kind identifies the category of the declared tools.
	Kind tool.Kind
	// Tokens is the local estimate, even when the model reports input usage.
	Tokens int
	// WindowRatio is Tokens divided by the full context window, or zero
	// when the window is unknown.
	WindowRatio float64
}

// ToolDeclarationBreakdown returns a fresh slice of nonzero estimates in
// function, MCP, skill, subagent, knowledge and other order. The rows sum
// to Estimate.ToolDeclarationTokens. It returns nil for a missing estimate
// or no tool tokens. Unknown kinds and totals without matching kind data
// appear under [tool.KindOther].
//
// To send the breakdown to a client, serialize the returned rows alongside
// the snapshot. Decoding the snapshot alone into a new value restores only
// the aggregate counts.
func (u ContextWindowUsage) ToolDeclarationBreakdown() []ToolDeclarationUsage {
	e := u.Estimate
	if e == nil || e.ToolDeclarationTokens == 0 {
		return nil
	}
	// A manually supplied or replaced aggregate may have no matching
	// breakdown. Never infer individual categories from the total.
	var total, size int
	for _, tokens := range e.toolTokens {
		if tokens != 0 {
			total += tokens
			size++
		}
	}
	if total != e.ToolDeclarationTokens {
		tokens := e.ToolDeclarationTokens
		return []ToolDeclarationUsage{{tool.KindOther, tokens, u.windowRatio(tokens)}}
	}
	rows := make([]ToolDeclarationUsage, 0, size)
	for i, tokens := range e.toolTokens {
		if tokens != 0 {
			rows = append(rows, ToolDeclarationUsage{declarationKinds[i], tokens, u.windowRatio(tokens)})
		}
	}
	return rows
}
