//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package model

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestContextWindowUsage(t *testing.T) {
	u := ContextWindowUsage{
		ContextWindow: 100,
		Estimate:      &RequestTokenEstimate{MessageTokens: 90, ToolDeclarationTokens: 20},
		UsedTokens:    110, Source: ContextUsageSourceEstimated,
	}
	require.InDelta(t, 1.1, u.UsageRatio(), 1e-9)
	_, ok := u.EstimationDelta()
	require.False(t, ok)

	u.Source, u.PromptTokens, u.UsedTokens = ContextUsageSourceReported, 70, 100
	delta, ok := u.EstimationDelta()
	require.True(t, ok)
	require.Equal(t, -10, delta)

	u.Estimate, u.ContextWindow = nil, 0
	_, ok = u.EstimationDelta()
	require.False(t, ok)
	require.Zero(t, u.UsageRatio())
}
