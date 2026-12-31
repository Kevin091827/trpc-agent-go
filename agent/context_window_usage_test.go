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
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/runner"
)

type exampleModel struct{}

func (exampleModel) Info() model.Info {
	return model.Info{Name: "example", ContextWindow: 4096}
}

func (exampleModel) GenerateContent(context.Context, *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		Done:    true,
		Choices: []model.Choice{{Message: model.NewAssistantMessage("Hello!")}},
		Usage:   &model.Usage{PromptTokens: 1024},
	}
	close(ch)
	return ch, nil
}

func ExampleWithContextWindowUsage() {
	a := llmagent.New("assistant", llmagent.WithModel(exampleModel{}))
	r := runner.NewRunner("app", a)
	defer r.Close()

	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		fmt.Printf("%s %d/%d (%.0f%%) %s\n", u.ModelName, u.UsedTokens,
			u.ContextWindow, 100*u.UsageRatio(), u.Source)
	})
	events, err := r.Run(context.Background(), "user", "session", model.NewUserMessage("Hi"), observe)
	if err != nil {
		fmt.Println(err)
		return
	}
	for range events {
	}
	// Output: example 1024/4096 (25%) reported
}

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
