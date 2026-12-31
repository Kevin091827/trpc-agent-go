//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package agent_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/model"
)

func TestContextWindowUsageRunOptions(t *testing.T) {
	counter := model.NewSimpleTokenCounter()
	observe := agent.WithContextWindowUsage(func(context.Context, model.ContextWindowUsage) {},
		agent.WithContextUsageTokenCounter(counter))
	options := agent.NewRunOptions(observe)
	disabled := options
	agent.WithContextWindowUsage(nil)(&disabled)
	callback, got := agent.ContextWindowUsageFromRunOptions(&disabled)
	require.Nil(t, callback)
	require.Nil(t, got)

	// Disabling a copy must leave the original observer and counter intact.
	callback, got = agent.ContextWindowUsageFromRunOptions(&options)
	require.NotNil(t, callback)
	require.Same(t, counter, got)
}
