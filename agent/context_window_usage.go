//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package agent

import (
	"context"

	"trpc.group/trpc-go/trpc-agent-go/model"
)

type contextUsageConfig struct {
	callback func(context.Context, model.ContextWindowUsage)
	counter  model.TokenCounter
}

// ContextUsageOption configures [WithContextWindowUsage].
type ContextUsageOption func(*contextUsageConfig)

// WithContextUsageTokenCounter selects the counter for local request estimates.
// A nil counter uses [model.NewSimpleTokenCounter]. This does not change
// token tailoring or compaction.
func WithContextUsageTokenCounter(counter model.TokenCounter) ContextUsageOption {
	return func(cfg *contextUsageConfig) { cfg.counter = counter }
}

// WithContextWindowUsage reports one snapshot when the LLM agent finishes
// consuming a model response stream. A BeforeModel short circuit, early
// termination, cancellation or a failed call without usage produces no snapshot.
//
// The callback runs synchronously with the model call's context and may retain
// the snapshot. Its invocation ID identifies the caller even if BeforeModel
// replaced the context. Keep the callback short. Parallel invocations can
// share the callback and counter, so both must be safe for concurrent use.
// A nil callback disables tracking.
func WithContextWindowUsage(
	callback func(context.Context, model.ContextWindowUsage),
	opts ...ContextUsageOption,
) RunOption {
	return func(run *RunOptions) {
		if callback == nil {
			run.contextUsage = nil
			return
		}
		cfg := &contextUsageConfig{callback: callback}
		for _, opt := range opts {
			if opt != nil {
				opt(cfg)
			}
		}
		run.contextUsage = cfg
	}
}

// ContextWindowUsageFromRunOptions returns the callback and optional counter
// for this run. A nil callback means tracking is disabled.
func ContextWindowUsageFromRunOptions(
	opts *RunOptions,
) (func(context.Context, model.ContextWindowUsage), model.TokenCounter) {
	if opts == nil || opts.contextUsage == nil {
		return nil, nil
	}
	return opts.contextUsage.callback, opts.contextUsage.counter
}
