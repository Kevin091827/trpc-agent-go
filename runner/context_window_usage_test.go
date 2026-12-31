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
)

func ExampleRunner_contextWindowUsage() {
	m := &staticModel{
		name: "example", content: "Hello!",
		usage: &model.Usage{PromptTokens: 1024},
	}
	a := llmagent.New("assistant", llmagent.WithModel(m))
	r := NewRunner("app", a)
	defer r.Close()

	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		fmt.Printf("%s %d/%d (%.0f%%) %s\n", u.ModelName, u.UsedTokens,
			u.ContextWindow, 100*u.UsageRatio(), u.Source)
	})
	events, err := r.Run(context.Background(), "user", "session", model.NewUserMessage("Hi"),
		agent.WithModelContextWindow(4096), observe)
	if err != nil {
		fmt.Println(err)
		return
	}
	for range events {
	}
	// Output: example 1024/4096 (25%) reported
}
