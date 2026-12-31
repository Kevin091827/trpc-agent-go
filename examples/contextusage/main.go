//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

// Package main 演示如何在业务代码中收集每次 LLM 调用的上下文窗口占用指标
// （含总览与 6 大分类/细粒度分段分布），用于前端进度条展示、上下文膨胀诊断或压缩策略决策。
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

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

type demoModel struct{}

func (m *demoModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "demo-resp-1",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("Sure, here is the weather forecast."),
		}},
		Usage: &model.Usage{
			PromptTokens:     512,
			CompletionTokens: 16,
			TotalTokens:      528,
		},
	}
	close(ch)
	return ch, nil
}

func (m *demoModel) Info() model.Info {
	return model.Info{Name: "demo-gpt-4o", ContextWindow: 128000}
}

func main() {
	ctx := context.Background()

	weatherTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ City string }) (string, error) {
			return "Sunny in " + in.City, nil
		},
		function.WithName("get_weather"),
		function.WithDescription("Get current weather for a city"),
	)

	a := llmagent.New(
		"assistant",
		llmagent.WithDescription("Helpful assistant"),
		llmagent.WithInstruction("Answer user questions concisely."),
		llmagent.WithGlobalInstruction("Follow organizational policy."),
		llmagent.WithModel(&demoModel{}),
		llmagent.WithTools([]tool.Tool{weatherTool}),
	)

	r := runner.NewRunner(
		"context-usage-demo",
		a,
		runner.WithSessionService(inmemory.NewSessionService()),
		runner.WithPlugins(plugin.NewGlobalInstruction("Never leak internal secrets.")),
	)

	// 按需开启上下文窗口占用追踪，使用等比校准模式并同时写入响应事件扩展字段。
	evCh, err := r.Run(
		ctx,
		"user-1",
		"session-1",
		model.NewUserMessage("What is the weather in Shenzhen?"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageCalibrationMode(model.CalibrationModeProportional),
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, usage *model.ContextWindowUsage) {
				raw, _ := json.MarshalIndent(usage, "", "  ")
				fmt.Printf("=== Context Window Usage (%s) ===\n%s\n", usage.Phase, string(raw))
			}),
		),
	)
	if err != nil {
		log.Fatal(err)
	}

	// 从事件流中直接读取上下文占用扩展信息，适合前端 SSE 实时更新进度条。
	for ev := range evCh {
		if u, ok, _ := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); ok {
			fmt.Printf("Event extension: used=%d/%d (%.2f%%)\n", u.UsedTokens, u.ContextWindow, u.UsageRatio*100)
		}
	}
}
