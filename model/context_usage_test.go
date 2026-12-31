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
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/tool"
)

type stubDeclTool struct {
	decl *tool.Declaration
}

func (s *stubDeclTool) Declaration() *tool.Declaration { return s.decl }

func TestCountToolsTokens(t *testing.T) {
	ctx := context.Background()
	counter := NewSimpleTokenCounter()

	tools := map[string]tool.Tool{
		"weather": &stubDeclTool{
			decl: &tool.Declaration{
				Name:        "weather",
				Description: "Get current weather for a city",
				InputSchema: &tool.Schema{
					Type:     "object",
					Required: []string{"city"},
					Properties: map[string]*tool.Schema{
						"city": {Type: "string", Description: "City name"},
					},
				},
			},
		},
		"calc": &stubDeclTool{
			decl: &tool.Declaration{
				Name:        "calc",
				Description: "Evaluate an arithmetic expression",
			},
		},
	}

	total, err := CountToolsTokens(ctx, counter, tools)
	require.NoError(t, err)
	require.Greater(t, total, 10)

	// Deterministic across repeated invocations.
	total2, err := CountToolsTokens(ctx, counter, tools)
	require.NoError(t, err)
	require.Equal(t, total, total2)
}

func TestContextWindowUsage_RecomputeOverhead(t *testing.T) {
	usage := &ContextWindowUsage{
		ContextWindow:   1000,
		PromptTokens:    250,
		CalibrationMode: CalibrationModeOverhead,
		Segments: []ContextSegment{
			{Category: ContextCategorySystemPrompt, Source: "instruction", EstimatedTokens: 100},
			{Category: ContextCategoryToolDefinitions, Source: "function_tools", EstimatedTokens: 50},
			{Category: ContextCategoryConversation, Source: "history", EstimatedTokens: 60},
		},
	}
	usage.Recompute()

	require.Equal(t, 210, usage.EstimatedTotal)
	require.Equal(t, 250, usage.UsedTokens)
	require.Equal(t, 40, usage.ProtocolOverheadTokens)
	require.InDelta(t, 0.25, usage.UsageRatio, 1e-9)

	require.Equal(t, 100, usage.Categories[ContextCategorySystemPrompt].CalibratedTokens)
	require.Equal(t, 40, usage.Categories[ContextCategoryProtocolOverhead].CalibratedTokens)
	require.InDelta(t, 0.04, usage.Categories[ContextCategoryProtocolOverhead].WindowRatio, 1e-9)
}

func TestContextWindowUsage_RecomputeProportional(t *testing.T) {
	usage := &ContextWindowUsage{
		ContextWindow:   1000,
		PromptTokens:    100,
		CalibrationMode: CalibrationModeProportional,
		Segments: []ContextSegment{
			{Category: ContextCategorySystemPrompt, Source: "instruction", EstimatedTokens: 10},
			{Category: ContextCategoryToolDefinitions, Source: "function_tools", EstimatedTokens: 10},
			{Category: ContextCategoryConversation, Source: "history", EstimatedTokens: 10},
		},
	}
	usage.Recompute()

	require.Equal(t, 30, usage.EstimatedTotal)
	require.Equal(t, 100, usage.UsedTokens)

	// Sum of calibrated segments must strictly equal PromptTokens (34 + 33 + 33 = 100).
	sum := 0
	for _, seg := range usage.Segments {
		sum += seg.CalibratedTokens
	}
	require.Equal(t, 100, sum)
	_, hasOverheadCat := usage.Categories[ContextCategoryProtocolOverhead]
	require.False(t, hasOverheadCat)
}

func TestContextWindowUsage_Clone(t *testing.T) {
	orig := &ContextWindowUsage{
		ContextWindow: 1000,
		Segments: []ContextSegment{
			{Category: ContextCategorySystemPrompt, Source: "instruction", EstimatedTokens: 50},
		},
	}
	orig.Recompute()
	cp := orig.Clone()
	cp.Segments[0].EstimatedTokens = 999
	cp.Categories[ContextCategorySystemPrompt] = CategoryUsage{EstimatedTokens: 999}

	require.Equal(t, 50, orig.Segments[0].EstimatedTokens)
	require.Equal(t, 50, orig.Categories[ContextCategorySystemPrompt].EstimatedTokens)
}
