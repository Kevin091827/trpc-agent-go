//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package llmflow_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/plugin"
	"trpc.group/trpc-go/trpc-agent-go/runner"
	"trpc.group/trpc-go/trpc-agent-go/session/inmemory"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

type usageTestModel struct {
	promptTokens  int
	contextWindow int
	tailor        bool
}

func (m *usageTestModel) GenerateContent(_ context.Context, req *model.Request) (<-chan *model.Response, error) {
	if m.tailor && len(req.Messages) > 1 {
		req.Messages = []model.Message{req.Messages[0], model.NewUserMessage("trimmed")}
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "resp-1",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("hello back"),
		}},
		Usage: &model.Usage{
			PromptTokens:     m.promptTokens,
			CompletionTokens: 10,
			TotalTokens:      m.promptTokens + 10,
		},
	}
	close(ch)
	return ch, nil
}

func (m *usageTestModel) Info() model.Info {
	return model.Info{Name: "usage-test-model", ContextWindow: m.contextWindow}
}

type customPromptPlugin struct{}

func (p *customPromptPlugin) Name() string { return "custom_context_plugin" }

func (p *customPromptPlugin) Register(r *plugin.Registry) {
	r.BeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
		if args != nil && args.Request != nil && len(args.Request.Messages) > 0 &&
			args.Request.Messages[0].Role == model.RoleSystem {
			args.Request.Messages[0].Content += "\n\n[Plugin] Extra domain policy."
		}
		return nil, nil
	})
}

func TestContextUsageTracking_EndToEnd(t *testing.T) {
	ctx := context.Background()

	fnTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ City string }) (string, error) { return in.City, nil },
		function.WithName("get_weather"),
		function.WithDescription("Get weather by city"),
	)
	mcpTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Repo string }) (string, error) { return in.Repo, nil },
		function.WithName("github_list_issues"),
		function.WithDescription("List GitHub issues"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceMCP, Group: "github"}),
	)
	subAgent := llmagent.New(
		"researcher",
		llmagent.WithDescription("Handles deep research"),
		llmagent.WithModel(&usageTestModel{promptTokens: 100, contextWindow: 16384}),
	)

	var callbackUsages []*model.ContextWindowUsage
	var afterModelUsage *model.ContextWindowUsage

	modelCallbacks := model.NewCallbacks().RegisterAfterModel(
		func(ctx context.Context, args *model.AfterModelArgs) (*model.AfterModelResult, error) {
			if inv, ok := agent.InvocationFromContext(ctx); ok {
				if u, found := agent.LatestContextUsage(inv); found {
					afterModelUsage = u
				}
			}
			return nil, nil
		},
	)

	mainAgent := llmagent.New(
		"assistant",
		llmagent.WithDescription("Primary assistant"),
		llmagent.WithInstruction("Answer user questions concisely."),
		llmagent.WithGlobalInstruction("Follow company safety rules."),
		llmagent.WithModel(&usageTestModel{promptTokens: 420, contextWindow: 16384}),
		llmagent.WithTools([]tool.Tool{fnTool, mcpTool}),
		llmagent.WithSubAgents([]agent.Agent{subAgent}),
		llmagent.WithModelCallbacks(modelCallbacks),
	)

	r := runner.NewRunner(
		"test-app",
		mainAgent,
		runner.WithSessionService(inmemory.NewSessionService()),
		runner.WithPlugins(
			plugin.NewGlobalInstruction("Org-wide compliance rule."),
			&customPromptPlugin{},
		),
	)

	evCh, err := r.Run(
		ctx,
		"user-1",
		"sess-1",
		model.NewUserMessage("What is the weather in Shenzhen?"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageCalibrationMode(model.CalibrationModeOverhead),
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageBeforeModelCallback(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var eventUsage *model.ContextWindowUsage
	for ev := range evCh {
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			cp := u
			eventUsage = &cp
		}
	}

	require.Len(t, callbackUsages, 2)
	require.Equal(t, model.ContextUsagePhaseBeforeModel, callbackUsages[0].Phase)
	require.Equal(t, model.ContextUsagePhaseAfterModel, callbackUsages[1].Phase)

	finalUsage := callbackUsages[1]
	require.Equal(t, 16384, finalUsage.ContextWindow)
	require.Equal(t, 420, finalUsage.PromptTokens)
	require.Equal(t, 420, finalUsage.UsedTokens)
	require.InDelta(t, float64(420)/16384.0, finalUsage.UsageRatio, 1e-9)

	// Verify all 6 top-level categories are populated.
	require.Greater(t, finalUsage.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, 0)
	require.Greater(t, finalUsage.Categories[model.ContextCategoryRules].EstimatedTokens, 0)
	require.Greater(t, finalUsage.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
	require.Greater(t, finalUsage.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
	require.Greater(t, finalUsage.Categories[model.ContextCategorySubAgentDefinitions].EstimatedTokens, 0)
	require.Greater(t, finalUsage.Categories[model.ContextCategoryConversation].EstimatedTokens, 0)

	// Verify AfterModel callback saw calibrated usage and event extension matched.
	require.NotNil(t, afterModelUsage)
	require.Equal(t, 420, afterModelUsage.PromptTokens)
	require.NotNil(t, eventUsage)
	require.Equal(t, 420, eventUsage.PromptTokens)
}

func TestContextUsageTracking_DisabledZeroState(t *testing.T) {
	ctx := context.Background()
	var seenUsage bool

	modelCallbacks := model.NewCallbacks().RegisterAfterModel(
		func(ctx context.Context, _ *model.AfterModelArgs) (*model.AfterModelResult, error) {
			if inv, ok := agent.InvocationFromContext(ctx); ok {
				_, seenUsage = agent.LatestContextUsage(inv)
			}
			return nil, nil
		},
	)

	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Hello"),
		llmagent.WithModel(&usageTestModel{promptTokens: 50, contextWindow: 8192}),
		llmagent.WithModelCallbacks(modelCallbacks),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))
	evCh, err := r.Run(ctx, "u1", "s1", model.NewUserMessage("hi"))
	require.NoError(t, err)
	for ev := range evCh {
		_, ok, _ := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey)
		require.False(t, ok)
	}
	require.False(t, seenUsage)
}

func BenchmarkContextUsage_Disabled(b *testing.B) {
	ctx := context.Background()
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Answer concisely."),
		llmagent.WithModel(&usageTestModel{promptTokens: 50, contextWindow: 8192}),
	)
	r := runner.NewRunner("bench-app", a, runner.WithSessionService(inmemory.NewSessionService()))
	msg := model.NewUserMessage("hello")

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		evCh, err := r.Run(ctx, "u1", "s1", msg)
		if err != nil {
			b.Fatal(err)
		}
		for range evCh {
		}
	}
}
