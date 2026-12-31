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

	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/model"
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
	a := llmagent.New("assistant", llmagent.WithModel(m), llmagent.WithTools([]tool.Tool{ping}))
	r := NewRunner("app", a)
	defer r.Close()

	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		fmt.Printf("%s %d/%d (%.0f%%) %s\n", u.ModelName, u.UsedTokens,
			u.ContextWindow, 100*u.UsageRatio(), u.Source)
		for _, item := range u.ToolDeclarationBreakdown() {
			fmt.Printf("%s declarations: %d estimated tokens (%.2f%%)\n",
				item.Kind, item.Tokens, 100*item.WindowRatio)
		}
	})
	events, err := r.Run(context.Background(), "user", "session", model.NewUserMessage("Hi"),
		agent.WithModelContextWindow(4096), observe)
	if err != nil {
		fmt.Println(err)
		return
	}
	for range events {
	}
	// Output:
	// example 1024/4096 (25%) reported
	// function declarations: 29 estimated tokens (0.71%)
}
