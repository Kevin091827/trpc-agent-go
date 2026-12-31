//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package contextusage_test

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/contextusage"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

type fakeModel struct {
	name          string
	contextWindow int
}

func (m *fakeModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response)
	close(ch)
	return ch, nil
}

func (m *fakeModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

func TestCollector_CheckpointRestoreAndToolClassification(t *testing.T) {
	ctx := context.Background()
	inv := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(
				agent.WithContextUsageCalibrationMode(model.CalibrationModeProportional),
			),
		)),
	)
	collector := contextusage.Attach(inv, inv.RunOptions.ContextUsage, 1)
	require.NotNil(t, collector)
	defer contextusage.Detach(inv)

	collector.RecordText(model.ContextCategoryRules, "global_instruction", "", "Always be accurate.")
	collector.RecordText(model.ContextCategorySystemPrompt, "instruction", "", "You are a helpful assistant.")
	cp := collector.Checkpoint()

	// Record history then restore (simulating sync compaction rebuild).
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage(strings.Repeat("old history ", 100)),
	})
	collector.Restore(cp)
	collector.RecordText(model.ContextCategoryConversation, "session_summary", "system", "Compact summary.")
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage("Latest question?"),
	})

	// Record tool-result skill injection; should credit skills_mcp_plugin and deduct from history.
	collector.RecordToolResultInjection(
		model.ContextCategorySkillsMCPPlugin,
		"skills_loaded",
		"pdf-reader",
		"Full SKILL.md body content for pdf-reader.",
	)

	fnTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ A int }) (int, error) { return in.A, nil },
		function.WithName("calc"),
		function.WithDescription("Calculator"),
	)
	mcpTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Q string }) (string, error) { return in.Q, nil },
		function.WithName("mcp_query"),
		function.WithDescription("MCP query"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceMCP, Group: "github"}),
	)
	subAgentTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Target string }) (string, error) { return in.Target, nil },
		function.WithName("transfer_to_agent"),
		function.WithDescription("Transfer to sub-agent"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceSubAgent}),
	)

	req := &model.Request{
		Messages: []model.Message{
			model.NewSystemMessage("Always be accurate.\n\nYou are a helpful assistant.\n\nCompact summary."),
			model.NewUserMessage("Latest question?"),
		},
		Tools: map[string]tool.Tool{
			"calc":              fnTool,
			"mcp_query":         mcpTool,
			"transfer_to_agent": subAgentTool,
		},
	}

	before := collector.FinalizeBeforeModel(ctx, inv, &fakeModel{name: "test-model", contextWindow: 8192}, req)
	require.NotNil(t, before)
	require.Equal(t, model.ContextUsagePhaseBeforeModel, before.Phase)
	require.Equal(t, 8192, before.ContextWindow)
	require.Greater(t, before.Categories[model.ContextCategoryRules].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySubAgentDefinitions].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategoryConversation].EstimatedTokens, 0)

	// Simulate in-adapter EnableTokenTailoring dropping a message.
	req.Messages = []model.Message{
		req.Messages[0],
		model.NewUserMessage("Short"),
	}
	after := collector.FinalizeAfterModel(ctx, req, &model.Response{
		Done:  true,
		Usage: &model.Usage{PromptTokens: 500},
	})
	require.NotNil(t, after)
	require.Equal(t, model.ContextUsagePhaseAfterModel, after.Phase)
	require.True(t, after.Tailored)
	require.Equal(t, 500, after.PromptTokens)
	require.Equal(t, 500, after.UsedTokens)

	// Proportional calibration sum must strictly match PromptTokens.
	sum := 0
	for _, seg := range after.Segments {
		sum += seg.CalibratedTokens
	}
	require.Equal(t, 500, sum)
}
