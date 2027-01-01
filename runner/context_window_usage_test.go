//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package runner

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/plugin"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

func ExampleRunner_contextWindowUsage() {
	m := &staticModel{
		name: "example", content: "Hello!",
		usage: &model.Usage{PromptTokens: 1024},
	}
	ping := function.NewFunctionTool(func(context.Context, *struct{}) (string, error) {
		return "pong", nil
	}, function.WithName("ping"), function.WithDescription("Check connectivity."))
	a := llmagent.New("assistant", llmagent.WithModel(m),
		llmagent.WithInstruction("Be kind."), llmagent.WithTools([]tool.Tool{ping}),
		// Omit the built-in tool guidance to keep the example's system count stable.
		llmagent.WithEnablePostToolPrompt(false))
	r := NewRunner("app", a)
	defer r.Close()

	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		fmt.Printf("%s %d/%d (%.0f%%) %s\n", u.ModelName, u.UsedTokens,
			u.ContextWindow, 100*u.UsageRatio(), u.Source)
		for _, item := range u.MessageBreakdown() {
			fmt.Printf("%s messages: %d estimated tokens (%.2f%%)\n",
				item.Category, item.Tokens, 100*item.WindowRatio)
		}
		for _, item := range u.ToolDeclarationBreakdown() {
			fmt.Printf("%s declarations: %d estimated tokens (%.2f%%)\n",
				item.Kind, item.Tokens, 100*item.WindowRatio)
		}
	})
	events, err := r.Run(context.Background(), "user", "session", model.NewUserMessage("Hi there"),
		agent.WithModelContextWindow(4096), observe)
	if err != nil {
		fmt.Println(err)
		return
	}
	for range events {
	}
	// Output:
	// example 1024/4096 (25%) reported
	// system messages: 2 estimated tokens (0.05%)
	// conversation messages: 2 estimated tokens (0.05%)
	// function declarations: 29 estimated tokens (0.71%)
}

func TestRunnerContextWindowUsageMessageBreakdown(t *testing.T) {
	m := &scriptedSurfaceModel{name: "example", responses: []model.Message{model.NewAssistantMessage("OK")}}
	callbacks := model.NewCallbacks().RegisterBeforeModel(
		func(_ context.Context, req *model.Request) (*model.Response, error) {
			if req.Messages[len(req.Messages)-1].Content == "rewrite" {
				req.Messages[0] = model.NewSystemMessage("custom policy")
			}
			return nil, nil
		})
	a := llmagent.New("assistant", llmagent.WithModel(m),
		llmagent.WithInstruction("be brief"), llmagent.WithGlobalInstruction("default"),
		llmagent.WithModelCallbacks(callbacks))
	r := NewRunner("app", a, WithPlugins(plugin.NewGlobalInstruction("policy")))
	defer r.Close()

	const window = 1024
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	run := func(input string, opts ...agent.RunOption) model.ContextWindowUsage {
		t.Helper()
		var snapshots []model.ContextWindowUsage
		observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
			snapshots = append(snapshots, u)
		}, agent.WithContextUsageTokenCounter(counter))
		opts = append(opts, agent.WithModelContextWindow(window), observe)
		events, err := r.Run(context.Background(), "user", "session", model.NewUserMessage(input), opts...)
		require.NoError(t, err)
		collectRunnerCompletionEvent(t, events)
		require.Len(t, snapshots, 1)
		u := snapshots[0]
		require.NotNil(t, u.Estimate)
		total := 0
		for _, row := range u.MessageBreakdown() {
			total += row.Tokens
		}
		require.Equal(t, u.Estimate.MessageTokens, total)
		return u
	}
	row := func(category model.MessageCategory, tokens int) model.MessageUsage {
		return model.MessageUsage{Category: category, Tokens: tokens, WindowRatio: float64(tokens) / window}
	}

	// Both separators count toward system, leaving only the two global
	// instructions in the global category.
	system := row(model.MessageCategorySystem, len("be brief")+2*len("\n\n"))
	first := run("Hi")
	require.Equal(t, "policy\n\ndefault\n\nbe brief", firstSystemMessageContent(m.LatestRequest().messages))
	require.ElementsMatch(t, []model.MessageUsage{
		system, row(model.MessageCategoryGlobalInstruction, len("policy")+len("default")),
		row(model.MessageCategoryConversation, len("Hi")),
	}, first.MessageBreakdown())

	second := run("again", agent.WithGlobalInstruction("override"))
	history := len("Hi") + len("OK") + len("again")
	require.Equal(t, "policy\n\noverride\n\nbe brief", firstSystemMessageContent(m.LatestRequest().messages))
	require.ElementsMatch(t, []model.MessageUsage{
		system, row(model.MessageCategoryGlobalInstruction, len("policy")+len("override")),
		row(model.MessageCategoryConversation, history),
	}, second.MessageBreakdown())

	third := run("rewrite")
	require.Equal(t, "custom policy", firstSystemMessageContent(m.LatestRequest().messages))
	require.ElementsMatch(t, []model.MessageUsage{
		row(model.MessageCategoryOther, len("custom policy")),
		row(model.MessageCategoryConversation, history+len("OK")+len("rewrite")),
	}, third.MessageBreakdown())
}
