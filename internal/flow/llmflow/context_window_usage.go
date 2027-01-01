//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package llmflow

import (
	"bytes"
	"context"
	"reflect"
	"slices"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/messageusage"
	"trpc.group/trpc-go/trpc-agent-go/internal/modelcontext"
	"trpc.group/trpc-go/trpc-agent-go/log"
	"trpc.group/trpc-go/trpc-agent-go/model"
)

const contextUsageCallIndexKey = "llmflow:context_usage_call_index"

type contextUsageTracker struct {
	snapshot model.ContextWindowUsage
	callback func(context.Context, model.ContextWindowUsage)
}

func withMessageSources(ctx context.Context, inv *agent.Invocation) context.Context {
	if inv != nil {
		if callback, _ := agent.ContextWindowUsageFromRunOptions(&inv.RunOptions); callback != nil {
			return messageusage.WithSources(ctx, inv, &messageusage.Sources[model.Request]{})
		}
	}
	return ctx
}

func newContextUsageTracker(
	ctx context.Context, inv *agent.Invocation, req *model.Request, m model.Model,
) *contextUsageTracker {
	callback, counter := agent.ContextWindowUsageFromRunOptions(&inv.RunOptions)
	if callback == nil {
		return nil
	}
	// Model steps run serially within an invocation. Child invocations get
	// their own state even when they inherit the same run options.
	index, _ := agent.GetStateValue[int](inv, contextUsageCallIndexKey)
	inv.SetState(contextUsageCallIndexKey, index+1)
	info := m.Info()
	window, ok := agent.ModelContextWindowFromRunOptions(&inv.RunOptions)
	if !ok {
		window, _ = modelcontext.ResolveContextWindowFromInfo(info)
	}
	snapshot := model.ContextWindowUsage{
		InvocationID:  inv.InvocationID,
		AgentName:     inv.AgentName,
		CallIndex:     index + 1,
		ModelName:     info.Name,
		ContextWindow: max(window, 0),
		Source:        model.ContextUsageSourceUnknown,
	}
	// Only the flow's final estimate consumes the recorded sources. An
	// independent estimate inside BeforeModel keeps its normal contract.
	if sources := messageusage.For[model.Request](ctx, inv); sources != nil {
		ctx = messageusage.WithSources(ctx, req, sources)
		defer func() { *sources = messageusage.Sources[model.Request]{} }()
	}
	if estimate := estimateContextUsage(ctx, counter, req); estimate != nil {
		snapshot.Estimate = estimate
		snapshot.UsedTokens = estimate.TotalTokens()
		snapshot.Source = model.ContextUsageSourceEstimated
	}
	return &contextUsageTracker{snapshot: snapshot, callback: callback}
}

func estimateContextUsage(
	ctx context.Context, counter model.TokenCounter, req *model.Request,
) *model.RequestTokenEstimate {
	defer func() {
		if recover() != nil {
			log.WarnfContext(ctx, "Context window estimation panicked")
		}
	}()
	estimate, err := model.EstimateRequestTokens(ctx, counter, req)
	if err != nil {
		log.WarnfContext(ctx, "Context window estimation failed")
		return nil
	}
	return &estimate
}

func (t *contextUsageTracker) observe(
	ctx context.Context, seq model.Seq[*model.Response],
) model.Seq[*model.Response] {
	return func(yield func(*model.Response) bool) {
		var lastOK, completeUsage, stopped bool
		seq(func(resp *model.Response) bool {
			// Read scalar counts before downstream callbacks can mutate them.
			// Usage can be repeated across frames. Prefer the last positive
			// non-partial report, then the last positive partial report.
			if resp != nil {
				lastOK = resp.Error == nil && resp.Object != model.ObjectTypeError
				if used := reportedInputTokens(resp.Usage); used > 0 && (!resp.IsPartial || !completeUsage) {
					t.snapshot.PromptTokens = resp.Usage.PromptTokens
					t.snapshot.UsedTokens = used
					t.snapshot.Source = model.ContextUsageSourceReported
					completeUsage = !resp.IsPartial
				}
			}
			stopped = !yield(resp)
			return !stopped
		})
		if stopped || ctx.Err() != nil || (!lastOK && t.snapshot.Source != model.ContextUsageSourceReported) {
			return
		}
		defer func() {
			if recover() != nil {
				log.WarnfContext(ctx, "Context window usage callback panicked")
			}
		}()
		t.callback(ctx, t.snapshot)
	}
}

func reportedInputTokens(usage *model.Usage) int {
	if usage == nil {
		return 0
	}
	if usage.PromptCacheAccounting != model.PromptCacheAccountingExclusive {
		return usage.PromptTokens
	}
	details := usage.PromptTokensDetails
	read := details.CacheReadTokens
	if read == 0 {
		// CachedTokens is a compatibility alias for the same reads.
		read = details.CachedTokens
	}
	return usage.PromptTokens + read + details.CacheCreationTokens
}

// recordPluginMessages accepts only insertions that leave the original messages
// intact and in order. A second possible alignment (duplicate messages) or a
// rewrite falls back to the usual BeforeModel matching and other category.
func recordPluginMessages(s *messageusage.Sources[model.Request], after []model.Message) {
	before := s.Expected.Messages
	if len(after) <= len(before) {
		return
	}
	indexes := make([]int, len(after))
	next := 0
	for i := range after {
		indexes[i] = -1
		if next < len(before) && reflect.DeepEqual(&after[i], &before[next]) {
			indexes[i] = next
			next++
		}
	}
	if next != len(before) {
		return
	}
	// A match skipped by the forward pass could replace the preceding
	// original in a right-to-left match. Its origin would be ambiguous.
	for i := len(after) - 1; i >= 0 && next > 0; i-- {
		if indexes[i] >= 0 {
			next--
		} else if reflect.DeepEqual(&after[i], &before[next-1]) {
			return
		}
	}
	s.PrePluginIndexes = indexes
	// Reuse the frozen history. Only plugin additions need a new snapshot
	// before agent callbacks can modify them in place.
	expected := slices.Clone(after)
	for i, original := range indexes {
		if original >= 0 {
			expected[i] = before[original]
		} else {
			freezeUsageMessages(expected[i : i+1])
		}
	}
	s.Expected.Messages = expected
}

// snapshotUsageMessages isolates mutable text and tool arguments for the
// BeforeModel comparison. Avoid duplicating media buffers or serializing
// arbitrary provider extensions for diagnostics.
func snapshotUsageMessages(messages []model.Message) *model.Request {
	before := slices.Clone(messages)
	freezeUsageMessages(before)
	return &model.Request{Messages: before}
}

func freezeUsageMessages(before []model.Message) {
	for i := range before {
		m := &before[i]
		if m.ProviderData != nil {
			record := *m.ProviderData
			record.Payload = bytes.Clone(record.Payload)
			m.ProviderData = &record
		}
		m.ContentParts = slices.Clone(m.ContentParts)
		for j, part := range m.ContentParts {
			if part.Text != nil {
				text := *part.Text
				m.ContentParts[j].Text = &text
			}
		}
		m.ToolCalls = slices.Clone(m.ToolCalls)
		for j, call := range m.ToolCalls {
			m.ToolCalls[j].Function.Arguments = bytes.Clone(call.Function.Arguments)
		}
	}
}
