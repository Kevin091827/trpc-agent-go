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
	"context"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/modelcontext"
	"trpc.group/trpc-go/trpc-agent-go/log"
	"trpc.group/trpc-go/trpc-agent-go/model"
)

const contextUsageCallIndexKey = "llmflow:context_usage_call_index"

type contextUsageTracker struct {
	snapshot model.ContextWindowUsage
	callback func(context.Context, model.ContextWindowUsage)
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
