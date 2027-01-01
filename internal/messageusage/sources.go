//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

// Package messageusage carries message sources for a single model step.
package messageusage

import "context"

// A processor may rebuild the request on the same invocation. Callbacks
// can replace the context or start a child run. Key each phase by its owner.
type key[T any] struct{ owner *T }

// Sources holds exceptions to the role-based categories for a single step.
// R is the request type, which lives in the importing model package.
type Sources[R any] struct {
	Global       []string
	Conversation string
	// Skills holds the overview and loaded content merged into the first system message.
	Skills []string
	// SkillResults maps a tool result or fallback message to just its injected text.
	SkillResults map[int]string
	// PrePluginIndexes maps Expected back to the request with global rules
	// applied. A negative index marks a plugin insertion. Nil means identity.
	PrePluginIndexes []int
	// Separate is true when a plugin created a new leading system message.
	Separate bool
	// Expected holds the pre-callback messages plus known plugin writes.
	Expected *R
}

// WithSources binds a record to an invocation, callback arguments or final
// request. An unrelated operation sharing the context cannot use the record.
func WithSources[T, R any](ctx context.Context, owner *T, s *Sources[R]) context.Context {
	return context.WithValue(ctx, key[T]{owner}, s)
}

// For returns nil for a different step or when tracking is disabled.
func For[R, T any](ctx context.Context, owner *T) *Sources[R] {
	if ctx == nil {
		return nil
	}
	s, _ := ctx.Value(key[T]{owner}).(*Sources[R])
	return s
}
