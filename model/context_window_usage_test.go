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
	"context"
	"encoding/json"
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/internal/messageusage"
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

func TestMessageBreakdown(t *testing.T) {
	require.Nil(t, (ContextWindowUsage{}).MessageBreakdown())
	require.Nil(t, (ContextWindowUsage{Estimate: &RequestTokenEstimate{}}).MessageBreakdown())
	system := NewSystemMessage("global\n\nhelp")
	req := NewRequest([]Message{system, system, NewUserMessage("ask")})
	sources := &messageusage.Sources[Request]{
		Global: []string{"global"}, Expected: NewRequest([]Message{system, NewUserMessage("ask")}),
	}
	ctx := messageusage.WithSources(context.Background(), req, sources)
	estimate, err := EstimateRequestTokens(ctx, NewSimpleTokenCounter(WithApproxRunesPerToken(1)), req)
	require.NoError(t, err)
	u := ContextWindowUsage{ContextWindow: 100, Estimate: &estimate, UsedTokens: 40, Source: ContextUsageSourceReported}
	rows := u.MessageBreakdown()
	// A duplicated system message cannot claim the same global instruction.
	require.Equal(t, []MessageUsage{
		{MessageCategorySystem, 6, 0.06}, {MessageCategoryGlobalInstruction, 6, 0.06},
		{MessageCategoryConversation, 3, 0.03}, {MessageCategoryOther, 12, 0.12},
	}, rows)
	rows[0].Tokens = 999
	u.ContextWindow = 0
	require.Equal(t, MessageUsage{MessageCategorySystem, 6, 0}, u.MessageBreakdown()[0])
	delta, ok := u.EstimationDelta()
	require.True(t, ok)
	require.Equal(t, 13, delta)
	raw, err := json.Marshal(u)
	require.NoError(t, err)
	var decoded ContextWindowUsage
	require.NoError(t, json.Unmarshal(raw, &decoded))
	require.Equal(t, []MessageUsage{{MessageCategoryOther, 27, 0}}, decoded.MessageBreakdown())
	estimate.MessageTokens = 1
	require.Equal(t, []MessageUsage{{MessageCategoryOther, 1, 0}}, u.MessageBreakdown())
}

type rangeOnlyCounter struct {
	rangeLenTokenCounter
	panicOnPart bool
}

func (c rangeOnlyCounter) CountTokens(context.Context, Message) (int, error) {
	if c.panicOnPart {
		panic("unsupported")
	}
	return 0, errors.New("unsupported")
}

func TestMessageBreakdownKeepsRangeEstimate(t *testing.T) {
	req := NewRequest([]Message{NewSystemMessage("a\n\nb"), NewUserMessage("c")})
	ctx := messageusage.WithSources(context.Background(), req, &messageusage.Sources[Request]{Global: []string{"a", "b"}})
	for _, panicOnPart := range []bool{false, true} {
		estimate, err := EstimateRequestTokens(ctx, rangeOnlyCounter{panicOnPart: panicOnPart}, req)
		require.NoError(t, err)
		u := ContextWindowUsage{Estimate: &estimate}
		require.Equal(t, []MessageUsage{{MessageCategoryOther, 2, 0}}, u.MessageBreakdown())
	}
	estimate, err := EstimateRequestTokens(ctx, rangeLenTokenCounter{}, req)
	require.NoError(t, err)
	u := ContextWindowUsage{Estimate: &estimate}
	require.Equal(t, []MessageUsage{{MessageCategoryGlobalInstruction, 1, 0}, {MessageCategoryConversation, 1, 0}}, u.MessageBreakdown())
}
