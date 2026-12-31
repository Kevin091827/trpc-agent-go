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
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/extension"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/model/failover"
	"trpc.group/trpc-go/trpc-agent-go/model/hedge"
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

type twoStepToolModel struct {
	step int
}

func (m *twoStepToolModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	m.step++
	ch := make(chan *model.Response, 1)
	if m.step == 1 {
		// 模拟 OpenAI 工具调用场景：IsPartial=false, Done=false, 且无 Usage（覆盖 R4）。
		ch <- &model.Response{
			ID:     "resp-tool-call",
			Object: model.ObjectTypeChatCompletion,
			Done:   false,
			Choices: []model.Choice{{
				Index: 0,
				Message: model.Message{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "tc-1",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "wrapped_echo",
							Arguments: []byte(`{"text":"ping"}`),
						},
					}},
				},
			}},
		}
	} else {
		ch <- &model.Response{
			ID:     "resp-final",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("done: pong"),
			}},
			Usage: &model.Usage{PromptTokens: 300, CompletionTokens: 10, TotalTokens: 310},
		}
	}
	close(ch)
	return ch, nil
}

func (m *twoStepToolModel) Info() model.Info {
	return model.Info{Name: "two-step-model", ContextWindow: 16384}
}

// R1 + R4 联合回归测试：
// 1. 经过 tool.WithMetadata 包装的普通同步函数工具可正常执行（不会误走流式路径失败）；
// 2. 第一轮工具调用响应为 IsPartial=false, Done=false, Usage=nil 时，仍正常触发最终快照回调与事件扩展；
// 3. 两轮调用共触发恰好 2 次回调和 2 个事件扩展。
func TestContextUsageTracking_WrappedToolExecutionAndToolCallWithoutUsage(t *testing.T) {
	ctx := context.Background()

	rawTool := function.NewFunctionTool(
		func(_ context.Context, in struct {
			Text string `json:"text"`
		}) (string, error) {
			return "echo:" + in.Text, nil
		},
		function.WithName("wrapped_echo"),
		function.WithDescription("Echo input text"),
	)
	wrappedTool := tool.WithMetadata(rawTool, tool.ToolMetadata{
		Source: tool.SourcePlugin,
		Group:  "my-ext",
	})

	var usages []*model.ContextWindowUsage
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Use tools when needed."),
		llmagent.WithModel(&twoStepToolModel{}),
		llmagent.WithTools([]tool.Tool{wrappedTool}),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	evCh, err := r.Run(
		ctx,
		"user-1",
		"sess-r1-r4",
		model.NewUserMessage("please call echo"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				usages = append(usages, u)
			}),
		),
	)
	require.NoError(t, err)

	var extUsages []model.ContextWindowUsage
	var sawToolResult bool
	for ev := range evCh {
		if ev.Response != nil && ev.Response.Error != nil {
			t.Fatalf("unexpected error event: %v", ev.Response.Error.Message)
		}
		if ev.Response != nil && ev.Response.IsToolResultResponse() {
			sawToolResult = true
		}
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			extUsages = append(extUsages, u)
		}
	}

	require.True(t, sawToolResult, "wrapped callable tool should execute successfully")
	require.Len(t, usages, 2, "both tool-call without usage and final answer must emit exactly one snapshot each")
	require.Len(t, extUsages, 2, "both model response events must carry context usage extension")
	require.Equal(t, 1, usages[0].LLMCallIndex)
	require.Equal(t, 0, usages[0].PromptTokens)
	require.Greater(t, usages[0].UsedTokens, 0)
	require.Equal(t, 2, usages[1].LLMCallIndex)
	require.Equal(t, 300, usages[1].PromptTokens)
	require.Equal(t, 300, usages[1].UsedTokens)
}

type innerStreamableTool struct{}

func (t *innerStreamableTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: "sync_facade_tool", Description: "inner streamable tool"}
}

func (t *innerStreamableTool) StreamableCall(_ context.Context, _ []byte) (*tool.StreamReader, error) {
	stream := tool.NewStream(1)
	stream.Writer.Send(tool.StreamChunk{Content: "should-not-stream"}, nil)
	stream.Writer.Close()
	return stream.Reader, nil
}

// syncFacadeTool 模拟自定义包装器：暴露 Original() 指向流式工具，但外层仅实现 CallableTool。
type syncFacadeTool struct {
	inner tool.Tool
}

func (s *syncFacadeTool) Declaration() *tool.Declaration { return s.inner.Declaration() }
func (s *syncFacadeTool) Original() tool.Tool            { return s.inner }
func (s *syncFacadeTool) Call(_ context.Context, _ []byte) (any, error) {
	return "sync-facade-ok", nil
}

type singleCallSyncFacadeModel struct {
	step int
}

func (m *singleCallSyncFacadeModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	m.step++
	ch := make(chan *model.Response, 1)
	if m.step == 1 {
		ch <- &model.Response{
			ID:     "resp-facade-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   false,
			Choices: []model.Choice{{
				Index: 0,
				Message: model.Message{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "tc-facade",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "sync_facade_tool",
							Arguments: []byte(`{}`),
						},
					}},
				},
			}},
		}
	} else {
		ch <- &model.Response{
			ID:     "resp-facade-2",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("finished"),
			}},
		}
	}
	close(ch)
	return ch, nil
}

func (m *singleCallSyncFacadeModel) Info() model.Info {
	return model.Info{Name: "facade-model", ContextWindow: 8192}
}

// F1 回归测试：内层支持流式、外层仅实现 CallableTool 且暴露 Original() 时，执行同步 Call 不应 panic。
func TestContextUsageTracking_SyncFacadeOverStreamableNoPanic(t *testing.T) {
	ctx := context.Background()
	facade := &syncFacadeTool{inner: &innerStreamableTool{}}
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Call tool."),
		llmagent.WithModel(&singleCallSyncFacadeModel{}),
		llmagent.WithTools([]tool.Tool{facade}),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	// 即使未开启上下文统计，也必须正常执行且不 panic。
	evCh, err := r.Run(ctx, "u1", "s-f1", model.NewUserMessage("go"))
	require.NoError(t, err)

	var sawToolResult bool
	for ev := range evCh {
		if ev.Response != nil && ev.Response.Error != nil {
			t.Fatalf("unexpected error event: %v", ev.Response.Error.Message)
		}
		if ev.Response != nil && ev.Response.IsToolResultResponse() {
			sawToolResult = true
		}
	}
	require.True(t, sawToolResult)
}

type lateUsageModel struct {
	step int
}

func (m *lateUsageModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	m.step++
	if m.step == 1 {
		ch := make(chan *model.Response, 2)
		// 第一帧：非分片工具调用，无 Usage，Done=false。
		ch <- &model.Response{
			ID:     "resp-late-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   false,
			Choices: []model.Choice{{
				Index: 0,
				Message: model.Message{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "tc-late",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "noop_tool",
							Arguments: []byte(`{}`),
						},
					}},
				},
			}},
		}
		// 第二帧：尾帧携带真实 PromptTokens=123。
		ch <- &model.Response{
			ID:     "resp-late-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Usage:  &model.Usage{PromptTokens: 123, CompletionTokens: 5, TotalTokens: 128},
		}
		close(ch)
		return ch, nil
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "resp-late-2",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("done"),
		}},
		Usage: &model.Usage{PromptTokens: 200, CompletionTokens: 5, TotalTokens: 205},
	}
	close(ch)
	return ch, nil
}

func (m *lateUsageModel) Info() model.Info {
	return model.Info{Name: "late-usage-model", ContextWindow: 8192}
}

// F2 回归测试：工具调用先到、真实 Usage 尾帧后到时，回调、Invocation 历史和事件扩展均采纳真实 PromptTokens=123 且仅发布一次。
func TestContextUsageTracking_LateUsageCalibration(t *testing.T) {
	ctx := context.Background()
	noopTool := function.NewFunctionTool(
		func(_ context.Context, _ struct{}) (string, error) { return "ok", nil },
		function.WithName("noop_tool"),
		function.WithDescription("noop"),
	)

	var callbackUsages []*model.ContextWindowUsage
	var invLatest *model.ContextWindowUsage
	modelCallbacks := model.NewCallbacks().RegisterAfterModel(
		func(ctx context.Context, _ *model.AfterModelArgs) (*model.AfterModelResult, error) {
			if inv, ok := agent.InvocationFromContext(ctx); ok {
				if u, found := agent.LatestContextUsage(inv); found {
					invLatest = u
				}
			}
			return nil, nil
		},
	)

	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Use noop_tool."),
		llmagent.WithModel(&lateUsageModel{}),
		llmagent.WithTools([]tool.Tool{noopTool}),
		llmagent.WithModelCallbacks(modelCallbacks),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	evCh, err := r.Run(
		ctx,
		"u1",
		"s-f2",
		model.NewUserMessage("run"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var extUsages []model.ContextWindowUsage
	for ev := range evCh {
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			extUsages = append(extUsages, u)
		}
	}

	require.Len(t, callbackUsages, 2)
	require.Equal(t, 123, callbackUsages[0].PromptTokens)
	require.Equal(t, 123, callbackUsages[0].UsedTokens)
	require.Equal(t, 200, callbackUsages[1].PromptTokens)
	require.NotNil(t, invLatest)
	require.Equal(t, 200, invLatest.PromptTokens)
	require.Len(t, extUsages, 2)
	require.Equal(t, 123, extUsages[0].PromptTokens)
	require.Equal(t, 200, extUsages[1].PromptTokens)
}

type nonDoneNoUsageModel struct{}

func (m *nonDoneNoUsageModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	// 非分片、无工具调用、无 Usage、Done=false，随后直接关闭流（覆盖 F3）。
	ch <- &model.Response{
		ID:     "resp-f3",
		Object: model.ObjectTypeChatCompletion,
		Done:   false,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("plain answer"),
		}},
	}
	close(ch)
	return ch, nil
}

func (m *nonDoneNoUsageModel) Info() model.Info {
	return model.Info{Name: "non-done-model", ContextWindow: 8192}
}

// F3 回归测试：非分片、无工具调用、无 Usage 且 Done=false 的响应在流结束时，不仅触发回调，发出事件前也已附加事件扩展。
func TestContextUsageTracking_FallbackAttachesEventExtension(t *testing.T) {
	ctx := context.Background()
	var callbackUsages []*model.ContextWindowUsage
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Answer directly."),
		llmagent.WithModel(&nonDoneNoUsageModel{}),
		llmagent.WithMaxLLMCalls(1),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	evCh, err := r.Run(
		ctx,
		"u1",
		"s-f3",
		model.NewUserMessage("hello"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var extUsages []model.ContextWindowUsage
	for ev := range evCh {
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			extUsages = append(extUsages, u)
		}
	}

	require.Len(t, callbackUsages, 1)
	require.Greater(t, callbackUsages[0].UsedTokens, 0)
	require.Len(t, extUsages, 1)
	require.Equal(t, callbackUsages[0].UsedTokens, extUsages[0].UsedTokens)
}

type answerThenPartialUsageModel struct{}

func (m *answerThenPartialUsageModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 2)
	// 先发非分片完整回答（无 Usage），再发分片 Usage 尾帧（覆盖 G2）。
	ch <- &model.Response{
		ID:     "answer-id",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("answer body"),
		}},
	}
	ch <- &model.Response{
		ID:        "usage-id",
		Object:    model.ObjectTypeChatCompletionChunk,
		IsPartial: true,
		Usage:     &model.Usage{PromptTokens: 123, CompletionTokens: 5, TotalTokens: 128},
	}
	close(ch)
	return ch, nil
}

func (m *answerThenPartialUsageModel) Info() model.Info {
	return model.Info{Name: "order-model", ContextWindow: 8192}
}

// G2 回归测试：非分片回答后跟分片 Usage 尾帧时，保持 answer -> usage 顺序且校准为 123。
func TestContextUsageTracking_PreservesOrderWhenPartialUsageFollowsAnswer(t *testing.T) {
	ctx := context.Background()
	var callbackUsages []*model.ContextWindowUsage
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Answer."),
		llmagent.WithModel(&answerThenPartialUsageModel{}),
		llmagent.WithMaxLLMCalls(1),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	evCh, err := r.Run(
		ctx,
		"u1",
		"s-g2",
		model.NewUserMessage("hi"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var seenOrder []string
	var extUsages []model.ContextWindowUsage
	for ev := range evCh {
		if ev.Response != nil {
			if ev.Response.Object == model.ObjectTypeChatCompletion && len(ev.Response.Choices) > 0 {
				seenOrder = append(seenOrder, "answer")
			} else if ev.Response.Object == model.ObjectTypeChatCompletionChunk && ev.Response.IsPartial {
				seenOrder = append(seenOrder, "usage")
			}
		}
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			extUsages = append(extUsages, u)
		}
	}

	require.Equal(t, []string{"answer", "usage"}, seenOrder)
	require.Len(t, callbackUsages, 1)
	require.Equal(t, 123, callbackUsages[0].PromptTokens)
	require.Len(t, extUsages, 1)
	require.Equal(t, 123, extUsages[0].PromptTokens)
}

type partialOnlyModel struct{}

func (m *partialOnlyModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 2)
	ch <- &model.Response{
		ID:        "p-1",
		Object:    model.ObjectTypeChatCompletionChunk,
		IsPartial: true,
		Choices: []model.Choice{{
			Index: 0,
			Delta: model.NewAssistantMessage("part1"),
		}},
	}
	ch <- &model.Response{
		ID:        "p-1",
		Object:    model.ObjectTypeChatCompletionChunk,
		IsPartial: true,
		Usage:     &model.Usage{PromptTokens: 123, CompletionTokens: 3, TotalTokens: 126},
	}
	close(ch)
	return ch, nil
}

func (m *partialOnlyModel) Info() model.Info {
	return model.Info{Name: "partial-only-model", ContextWindow: 8192}
}

// G3 回归测试：仅有分片的响应流结束时，发出独立诊断事件携带最终校准快照（PromptTokens=123）。
func TestContextUsageTracking_PartialOnlyStreamEmitsDiagnosticExtension(t *testing.T) {
	ctx := context.Background()
	var callbackUsages []*model.ContextWindowUsage
	a := llmagent.New(
		"assistant",
		llmagent.WithInstruction("Answer."),
		llmagent.WithModel(&partialOnlyModel{}),
		llmagent.WithMaxLLMCalls(1),
	)
	r := runner.NewRunner("test-app", a, runner.WithSessionService(inmemory.NewSessionService()))

	evCh, err := r.Run(
		ctx,
		"u1",
		"s-g3",
		model.NewUserMessage("hi"),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var extUsages []model.ContextWindowUsage
	for ev := range evCh {
		if u, ok, extErr := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); extErr == nil && ok {
			extUsages = append(extUsages, u)
		}
	}

	require.Len(t, callbackUsages, 1)
	require.Equal(t, 123, callbackUsages[0].PromptTokens)
	require.Len(t, extUsages, 1)
	require.Equal(t, 123, extUsages[0].PromptTokens)
}

// 1 rune = 1 token 的精确计数器，用于验证分项估算与最终请求严格对齐。
type runeTokenCounter struct{}

func (runeTokenCounter) CountTokens(_ context.Context, msg model.Message) (int, error) {
	return len([]rune(msg.Content)), nil
}

func (c runeTokenCounter) CountTokensRange(ctx context.Context, msgs []model.Message, start, end int) (int, error) {
	total := 0
	for i := start; i < end; i++ {
		t, _ := c.CountTokens(ctx, msgs[i])
		total += t
	}
	return total, nil
}

type exactEchoPromptTokensModel struct {
	name          string
	contextWindow int
	fail          bool
	headOutMax    int
}

func (m *exactEchoPromptTokensModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	if m.fail {
		return nil, errors.New("primary failed")
	}
	if m.headOutMax > 0 {
		tailored, err := model.NewHeadOutStrategy(runeTokenCounter{}).TailorMessages(ctx, req.Messages, m.headOutMax)
		if err == nil {
			req.Messages = tailored
		}
	}
	pt, _ := (runeTokenCounter{}).CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "exact-1",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("ok"),
		}},
		Usage: &model.Usage{PromptTokens: pt, CompletionTokens: 2, TotalTokens: pt + 2},
	}
	close(ch)
	return ch, nil
}

func (m *exactEchoPromptTokensModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

type funcBeforeModelPlugin struct {
	name string
	fn   func(req *model.Request)
}

func (p *funcBeforeModelPlugin) Name() string { return p.name }
func (p *funcBeforeModelPlugin) Register(r *plugin.Registry) {
	r.BeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
		if args != nil && args.Request != nil {
			p.fn(args.Request)
		}
		return nil, nil
	})
}

type demoExtension struct {
	name  string
	tools []tool.Tool
}

func (e *demoExtension) Name() string               { return e.name }
func (e *demoExtension) Register(r *extension.Registry) { r.Tools(e.tools...) }

// P1-2 & P1-3 回归测试：覆盖 BeforeModel 追加、插件前插 System、插件替换 System、插件追加 User 后裁剪（无重复计数）。
func TestContextUsageTracking_CallbackPluginMutationsAndTailoring(t *testing.T) {
	ctx := context.Background()

	runCase := func(
		t *testing.T,
		m model.Model,
		mc *model.Callbacks,
		plugins ...plugin.Plugin,
	) *model.ContextWindowUsage {
		t.Helper()
		var got *model.ContextWindowUsage
		a := llmagent.New(
			"a",
			llmagent.WithInstruction("X"), // 1 rune
			llmagent.WithModel(m),
			llmagent.WithModelCallbacks(mc),
		)
		rOpts := []runner.Option{runner.WithSessionService(inmemory.NewSessionService())}
		if len(plugins) > 0 {
			rOpts = append(rOpts, runner.WithPlugins(plugins...))
		}
		r := runner.NewRunner("app", a, rOpts...)
		evCh, err := r.Run(
			ctx, "u1", "s1",
			model.NewUserMessage(strings.Repeat("u", 400)),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(runeTokenCounter{}),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
					got = u
				}),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotNil(t, got)
		return got
	}

	// 1. 普通 BeforeModel 在原指令后追加 500 字 -> EstimatedTotal 准确包含 500 字。
	cbAppend := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
		args.Request.Messages[0].Content += "\n\n" + strings.Repeat("b", 500)
		return nil, nil
	})
	u1 := runCase(t, &exactEchoPromptTokensModel{name: "m", contextWindow: 8192}, cbAppend)
	require.Equal(t, 901, u1.EstimatedTotal)
	require.Equal(t, 500+1, u1.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)

	// 2. 已有 System 时插件前插 1000 字 System -> 准确归给 plugin（不再误归尾消息）。
	pPrependSys := &funcBeforeModelPlugin{
		name: "p_prepend_sys",
		fn: func(req *model.Request) {
			req.Messages = append([]model.Message{model.NewSystemMessage(strings.Repeat("p", 1000))}, req.Messages...)
		},
	}
	u2 := runCase(t, &exactEchoPromptTokensModel{name: "m", contextWindow: 8192}, nil, pPrependSys)
	require.Equal(t, 1000, u2.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	require.Equal(t, 1401, u2.EstimatedTotal)

	// 3. 插件替换原 System -> 被替换的旧内容移除，仅计新内容。
	pReplaceSys := &funcBeforeModelPlugin{
		name: "p_replace_sys",
		fn: func(req *model.Request) {
			req.Messages[0].Content = strings.Repeat("r", 1000)
		},
	}
	u3 := runCase(t, &exactEchoPromptTokensModel{name: "m", contextWindow: 8192}, nil, pReplaceSys)
	require.Equal(t, 0, u3.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
	require.Equal(t, 1000, u3.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	require.Equal(t, 1400, u3.EstimatedTotal)

	// 4. 插件追加 80 字 User 后经 HeadOut 裁剪（预算 100 -> 仅保留 System(1) + Plugin User(80)）-> 合计 81，ProtocolOverhead=0。
	pAppendUser := &funcBeforeModelPlugin{
		name: "p_append_user",
		fn: func(req *model.Request) {
			req.Messages = append(req.Messages, model.NewUserMessage(strings.Repeat("z", 80)))
		},
	}
	u4 := runCase(t, &exactEchoPromptTokensModel{name: "m", contextWindow: 8192, headOutMax: 100}, nil, pAppendUser)
	require.True(t, u4.Tailored)
	require.Equal(t, 81, u4.PromptTokens)
	require.Equal(t, 81, u4.EstimatedTotal)
	require.Equal(t, 0, u4.ProtocolOverheadTokens)
	require.Equal(t, 80, u4.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	require.Equal(t, 0, u4.Categories[model.ContextCategoryConversation].EstimatedTokens)
}

// P1 (Failover) 回归测试：首选模型失败切换到备用模型并裁剪时，窗口分母取备用模型 4096 且 Tailored=true。
func TestContextUsageTracking_FailoverUsesBackupWindowAndTailoring(t *testing.T) {
	ctx := context.Background()
	primary := &exactEchoPromptTokensModel{name: "primary", contextWindow: 16384, fail: true}
	backup := &exactEchoPromptTokensModel{name: "backup", contextWindow: 4096, headOutMax: 50}
	fo, err := failover.New(failover.WithCandidates(primary, backup))
	require.NoError(t, err)

	var got *model.ContextWindowUsage
	a := llmagent.New(
		"a",
		llmagent.WithInstruction("S"),
		llmagent.WithModel(fo),
	)
	r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
	evCh, err := r.Run(
		ctx, "u1", "s-fo",
		model.NewUserMessage("latest short question"),
		agent.WithMessages([]model.Message{
			model.NewUserMessage(strings.Repeat("u", 200)),
			model.NewAssistantMessage(strings.Repeat("a", 200)),
			model.NewUserMessage("latest short question"),
		}),
		agent.WithContextUsageTracking(
			agent.WithContextUsageTokenCounter(runeTokenCounter{}),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				got = u
			}),
		),
	)
	require.NoError(t, err)
	for range evCh {
	}
	require.NotNil(t, got)
	require.Equal(t, "backup", got.ModelName)
	require.Equal(t, 4096, got.ContextWindow)
	require.True(t, got.Tailored)
	require.Equal(t, got.PromptTokens, got.EstimatedTotal)
}

// P1-1 & P2 回归测试：
// 1. 扩展工具不包装（保持原始指针）且归类为 skills_mcp_plugin/plugin_tools；
// 2. 外部工具不包装（按指针过滤有效）；
// 3. Agent 设 proportional + EmitEvent(true) + BeforeModel(true)，Run 显式传 false + Callback 时正确合并。
func TestContextUsageTracking_NoToolWrappingAndConfigMerge(t *testing.T) {
	ctx := context.Background()

	extTool := function.NewFunctionTool(
		func(_ context.Context, _ struct{}) (string, error) { return "ok", nil },
		function.WithName("ext_fn"),
		function.WithDescription("extension function tool"),
	)
	externalTool := function.NewFunctionTool(
		func(_ context.Context, _ struct{}) (string, error) { return "ok", nil },
		function.WithName("external_fn"),
		function.WithDescription("external function tool"),
	)

	var filterSawOriginalPointer bool
	var callbackUsages []*model.ContextWindowUsage

	a := llmagent.New(
		"a",
		llmagent.WithInstruction("Hi"),
		llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}),
		llmagent.WithExtensions(&demoExtension{name: "my-ext", tools: []tool.Tool{extTool}}),
		llmagent.WithContextUsageTracking(
			agent.WithContextUsageCalibrationMode(model.CalibrationModeProportional),
			agent.WithContextUsageEmitEvent(true),
			agent.WithContextUsageBeforeModelCallback(true),
		),
	)
	// 验证扩展工具保持原始实例引用（未被包装）。
	foundOrigExt := false
	for _, tl := range a.Tools() {
		if tl == extTool {
			foundOrigExt = true
		}
	}
	require.True(t, foundOrigExt, "extension tool instance must not be wrapped")

	r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
	evCh, err := r.Run(
		ctx, "u1", "s-merge",
		model.NewUserMessage("hello"),
		agent.WithExternalTools([]tool.Tool{externalTool}),
		agent.WithToolFilter(func(_ context.Context, tl tool.Tool) bool {
			if tl == externalTool {
				filterSawOriginalPointer = true
			}
			return true
		}),
		agent.WithContextUsageTracking(
			agent.WithContextUsageEmitEvent(false),
			agent.WithContextUsageBeforeModelCallback(false),
			agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) {
				callbackUsages = append(callbackUsages, u)
			}),
		),
	)
	require.NoError(t, err)

	var sawEventExt bool
	for ev := range evCh {
		if _, ok, _ := event.GetExtension[model.ContextWindowUsage](ev, event.ContextUsageExtensionKey); ok {
			sawEventExt = true
		}
	}

	require.True(t, filterSawOriginalPointer, "WithToolFilter must receive original external tool pointer")
	require.False(t, sawEventExt, "Run-level EmitEvent(false) must override Agent-level EmitEvent(true)")
	require.Len(t, callbackUsages, 1, "Run-level BeforeModelCallback(false) must override Agent-level true")
	require.Equal(t, model.CalibrationModeProportional, callbackUsages[0].CalibrationMode, "Run-level tracking must preserve Agent-level CalibrationModeProportional")
	require.Greater(t, callbackUsages[0].Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0, "untagged extension FunctionTool must classify under skills_mcp_plugin")
}

// P1-1 竞态回归测试：failover.GenerateContent 返回后调用方并发读取原始 req.Messages 无数据竞争且不被改写。
func TestContextUsageTracking_FailoverAsyncRequestReadNoRace(t *testing.T) {
	ctx := context.Background()
	primary := &exactEchoPromptTokensModel{name: "primary", contextWindow: 16384, fail: true}
	backup := &exactEchoPromptTokensModel{name: "backup", contextWindow: 4096, headOutMax: 50}
	fo, err := failover.New(failover.WithCandidates(primary, backup))
	require.NoError(t, err)

	req := &model.Request{
		Messages: []model.Message{
			model.NewSystemMessage("S"),
			model.NewUserMessage(strings.Repeat("u", 200)),
			model.NewAssistantMessage(strings.Repeat("a", 200)),
			model.NewUserMessage("latest"),
		},
	}
	ch, err := fo.GenerateContent(ctx, req)
	require.NoError(t, err)
	// 调用方在 GenerateContent 返回后立即并发读取 req.Messages，不应触发数据竞争也不应被裁剪覆盖。
	require.Len(t, req.Messages, 4)
	for range ch {
	}
	require.Len(t, req.Messages, 4)
}

// P1-2 六大边界场景回归测试 + P2（未知备用窗口、嵌套 Failover、同名工具冲突）。
func TestContextUsageTracking_SixEdgeCasesAndP2(t *testing.T) {
	ctx := context.Background()

	// 支持计数 ContentParts 文本的精确计数器（1 rune = 1 token）。
	partsCounter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))

	// 场景 1：BeforeModel 删除 400 字注入 User 消息 -> Final=2, EstimatedTotal=2。
	t.Run("delete_user_message", func(t *testing.T) {
		var got *model.ContextWindowUsage
		cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			// 删除注入的 400 字 User 消息（index 1）。
			args.Request.Messages = append(args.Request.Messages[:1], args.Request.Messages[2:]...)
			return nil, nil
		})
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}), llmagent.WithModelCallbacks(cb))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-del", model.NewUserMessage("U"),
			agent.WithInjectedContextMessages([]model.Message{model.NewUserMessage(strings.Repeat("x", 400))}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 2, got.EstimatedTotal)
	})

	// 场景 2：将 400 字注入 User 消息替换为 1 字 -> Final=3, EstimatedTotal=3。
	t.Run("replace_user_message", func(t *testing.T) {
		var got *model.ContextWindowUsage
		cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			args.Request.Messages[1].Content = "Z"
			return nil, nil
		})
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}), llmagent.WithModelCallbacks(cb))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-rep", model.NewUserMessage("U"),
			agent.WithInjectedContextMessages([]model.Message{model.NewUserMessage(strings.Repeat("x", 400))}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 3, got.EstimatedTotal)
	})

	// 场景 3：插件修改 401 字 Instruction 的最后 1 字 -> Final=402, EstimatedTotal=402（400 原指令 + 1 插件 + 1 用户）。
	t.Run("partial_edit_instruction_last_char", func(t *testing.T) {
		var got *model.ContextWindowUsage
		pEdit := &funcBeforeModelPlugin{
			name: "p_edit_last",
			fn: func(req *model.Request) {
				req.Messages[0].Content = strings.Repeat("a", 400) + "b"
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction(strings.Repeat("a", 401)), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pEdit))
		evCh, err := r.Run(ctx, "u1", "s-edit", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 402, got.EstimatedTotal)
		require.Equal(t, 400, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// 场景 4：插件给已有 User 追加 400 字文本 ContentPart -> Final=402, EstimatedTotal=402。
	t.Run("append_text_content_part", func(t *testing.T) {
		var got *model.ContextWindowUsage
		partText := strings.Repeat("p", 400)
		pPart := &funcBeforeModelPlugin{
			name: "p_part",
			fn: func(req *model.Request) {
				idx := len(req.Messages) - 1
				req.Messages[idx].ContentParts = append(req.Messages[idx].ContentParts, model.ContentPart{
					Type: model.ContentTypeText,
					Text: &partText,
				})
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pPart))
		evCh, err := r.Run(ctx, "u1", "s-part", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 402, got.EstimatedTotal)
		require.Equal(t, 400, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// 场景 5：HeadOut 裁剪后保留 80 字注入 System 消息（injected_context）-> Final=82, EstimatedTotal=82。
	t.Run("tailoring_preserves_injected_system", func(t *testing.T) {
		var got *model.ContextWindowUsage
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192, headOutMax: 100}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-injsys", model.NewUserMessage("U"),
			agent.WithInjectedContextMessages([]model.Message{model.NewSystemMessage(strings.Repeat("k", 80))}),
			agent.WithMessages([]model.Message{
				model.NewUserMessage(strings.Repeat("o", 200)),
				model.NewAssistantMessage(strings.Repeat("a", 200)),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.True(t, got.Tailored)
		require.Equal(t, 82, got.EstimatedTotal)
		require.Equal(t, 81, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
	})

	// 场景 6：两个插件分别给同一条 User 追加 80 和 40 字后经 HeadOut 裁剪 -> plugin=120, history=1, system=1, total=122。
	t.Run("two_plugins_same_user_tailored", func(t *testing.T) {
		var got *model.ContextWindowUsage
		p1 := &funcBeforeModelPlugin{
			name: "p1",
			fn: func(req *model.Request) {
				req.Messages[len(req.Messages)-1].Content += strings.Repeat("x", 80)
			},
		}
		p2 := &funcBeforeModelPlugin{
			name: "p2",
			fn: func(req *model.Request) {
				req.Messages[len(req.Messages)-1].Content += strings.Repeat("y", 40)
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192, headOutMax: 150}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(p1, p2))
		evCh, err := r.Run(ctx, "u1", "s-2p", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage(strings.Repeat("o", 200)),
				model.NewAssistantMessage(strings.Repeat("a", 200)),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.True(t, got.Tailored)
		require.Equal(t, 122, got.EstimatedTotal)
		require.Equal(t, 120, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
	})

	// P2-a：备用模型窗口未知时清空旧分母（不继承失败主模型 16384）。
	t.Run("failover_unknown_backup_window_clears_primary_window", func(t *testing.T) {
		var got *model.ContextWindowUsage
		primary := &exactEchoPromptTokensModel{name: "primary", contextWindow: 16384, fail: true}
		backup := &exactEchoPromptTokensModel{name: "private-unknown-model", contextWindow: 0}
		fo, err := failover.New(failover.WithCandidates(primary, backup))
		require.NoError(t, err)
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(fo))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-unk", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, "private-unknown-model", got.ModelName)
		require.Equal(t, 0, got.ContextWindow)
	})

	// P2-b：嵌套 Failover 保留最内层实际成功候选模型（4096）。
	t.Run("nested_failover_keeps_innermost_candidate", func(t *testing.T) {
		var got *model.ContextWindowUsage
		p1 := &exactEchoPromptTokensModel{name: "p1", contextWindow: 16384, fail: true}
		b4096 := &exactEchoPromptTokensModel{name: "leaf-4096", contextWindow: 4096}
		innerFO, err := failover.New(failover.WithCandidates(p1, b4096))
		require.NoError(t, err)
		outerFO, err := failover.New(failover.WithCandidates(innerFO))
		require.NoError(t, err)

		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(outerFO))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-nested", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, "leaf-4096", got.ModelName)
		require.Equal(t, 4096, got.ContextWindow)
	})

	// P2-c：用户工具与扩展工具同名时，用户工具胜出并归类为 tool_definitions（而非 skills_mcp_plugin）。
	t.Run("same_name_user_tool_wins_over_extension_tool", func(t *testing.T) {
		var got *model.ContextWindowUsage
		userLookup := function.NewFunctionTool(
			func(_ context.Context, _ struct{}) (string, error) { return "user", nil },
			function.WithName("lookup"),
			function.WithDescription("user lookup tool"),
		)
		extLookup := function.NewFunctionTool(
			func(_ context.Context, _ struct{}) (string, error) { return "ext", nil },
			function.WithName("lookup"),
			function.WithDescription("ext lookup tool"),
		)
		a := llmagent.New(
			"a",
			llmagent.WithInstruction("S"),
			llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}),
			llmagent.WithTools([]tool.Tool{userLookup}),
			llmagent.WithExtensions(&demoExtension{name: "ext-dup", tools: []tool.Tool{extLookup}}),
		)
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-dup", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Greater(t, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
		require.Equal(t, 0, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})
}

// 值类型工具，含动态装入 map 的 any 字段（覆盖 P1-1 panic）。
type valueAnyTool struct {
	name    string
	Options any
}

func (t valueAnyTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: t.name, Description: "value tool with any field"}
}

// 直接包含 map 字段的不可比较值类型工具（覆盖 P1-1 非可比较扩展工具分类）。
type valueMapTool struct {
	name string
	M    map[string]int
}

func (t valueMapTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: t.name, Description: "value tool with map field"}
}

// 空 partial 后再报错的模型，用于测试 Hedge 选中另一路 Failover（覆盖 P2-1）。
type emptyPartialThenErrorModel struct {
	name          string
	contextWindow int
}

func (m *emptyPartialThenErrorModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 2)
	ch <- &model.Response{ID: "e-1", Object: model.ObjectTypeChatCompletionChunk, IsPartial: true}
	ch <- &model.Response{
		ID:     "e-1",
		Object: model.ObjectTypeError,
		Done:   true,
		Error:  &model.ResponseError{Type: model.ErrorTypeAPIError, Message: "upstream failed"},
	}
	close(ch)
	return ch, nil
}

func (m *emptyPartialThenErrorModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// 裁剪后返回无 Usage 完整响应、并在 defer 中恢复原 req.Messages 的自定义 IterModel（覆盖 P2-2）。
type deferRestoreIterModel struct {
	name          string
	contextWindow int
}

func (m *deferRestoreIterModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	return nil, errors.New("unused")
}

func (m *deferRestoreIterModel) GenerateContentIter(_ context.Context, req *model.Request) (model.Seq[*model.Response], error) {
	orig := req.Messages
	return func(yield func(*model.Response) bool) {
		defer func() {
			req.Messages = orig
		}()
		// 裁剪为仅保留 System(1) + 最新短 User(1) = 2。
		req.Messages = []model.Message{orig[0], orig[len(orig)-1]}
		yield(&model.Response{
			ID:     "iter-no-usage",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("ok"),
			}},
		})
	}, nil
}

func (m *deferRestoreIterModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// 第三轮复审回归测试：覆盖 P1-1、P1-2、P1-3 及 P2-1/P2-2。
func TestContextUsageTracking_RecheckThirdRoundAllFixes(t *testing.T) {
	ctx := context.Background()
	partsCounter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))

	// P1-1：值类型工具（含装入 map 的 any 字段 + 含 map 字段）不 panic 且扩展工具正确归类。
	t.Run("value_type_uncomparable_tools_no_panic", func(t *testing.T) {
		var got *model.ContextWindowUsage
		tAny := valueAnyTool{name: "any_tool", Options: map[string]any{"limit": 10}}
		tMap := valueMapTool{name: "ext_map_tool", M: map[string]int{"k": 1}}

		a := llmagent.New(
			"a",
			llmagent.WithInstruction("S"),
			llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}),
			llmagent.WithTools([]tool.Tool{tAny}),
			llmagent.WithExtensions(&demoExtension{name: "ext-map", tools: []tool.Tool{tMap}}),
		)
		r := runner.NewRunner("app", a,
			runner.WithSessionService(inmemory.NewSessionService()),
			runner.WithPlugins(plugin.NewGlobalInstruction("Global rule.")),
		)
		evCh, err := r.Run(ctx, "u1", "s-val", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(partsCounter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for ev := range evCh {
			if ev.Response != nil && ev.Response.Error != nil {
				t.Fatalf("unexpected error event: %v", ev.Response.Error.Message)
			}
		}
		require.NotNil(t, got)
		require.Greater(t, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
		require.Greater(t, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
	})

	// P1-2a：3 轮 User 都追加相同 80 字后缀，HeadOut 只留末轮 -> plugin=80, history=1, system=1, total=82。
	t.Run("three_users_same_plugin_suffix_tailored_to_last", func(t *testing.T) {
		var got *model.ContextWindowUsage
		suffix := strings.Repeat("q", 80)
		pSuffix := &funcBeforeModelPlugin{
			name: "p_suffix",
			fn: func(req *model.Request) {
				for i := range req.Messages {
					if req.Messages[i].Role == model.RoleUser {
						req.Messages[i].Content += suffix
					}
				}
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192, headOutMax: 100}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pSuffix))
		evCh, err := r.Run(ctx, "u1", "s-3u", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage("A"),
				model.NewAssistantMessage("R1"),
				model.NewUserMessage("B"),
				model.NewAssistantMessage("R2"),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(partsCounter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.True(t, got.Tailored)
		require.Equal(t, 82, got.EstimatedTotal)
		require.Equal(t, 80, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
	})

	// P1-3a：在 400 字 System 正中插入 1 字 -> EstimatedTotal=402（400 指令 + 1 插件 + 1 用户）。
	t.Run("middle_insert_in_system_prompt", func(t *testing.T) {
		var got *model.ContextWindowUsage
		pMid := &funcBeforeModelPlugin{
			name: "p_mid",
			fn: func(req *model.Request) {
				s := req.Messages[0].Content
				req.Messages[0].Content = s[:200] + "Z" + s[200:]
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction(strings.Repeat("a", 400)), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pMid))
		evCh, err := r.Run(ctx, "u1", "s-mid", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 402, got.EstimatedTotal)
		require.Equal(t, 400, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
		require.Equal(t, 1, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// P1-3b：插件 A 追加 400 字，插件 B 将整条 User 替换为 1 字 -> EstimatedTotal=2。
	t.Run("plugin_a_append_then_plugin_b_redact_user", func(t *testing.T) {
		var got *model.ContextWindowUsage
		pA := &funcBeforeModelPlugin{
			name: "p_a",
			fn: func(req *model.Request) {
				req.Messages[len(req.Messages)-1].Content += strings.Repeat("x", 400)
			},
		}
		pB := &funcBeforeModelPlugin{
			name: "p_b",
			fn: func(req *model.Request) {
				req.Messages[len(req.Messages)-1].Content = "R"
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pA, pB))
		evCh, err := r.Run(ctx, "u1", "s-redact", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 2, got.EstimatedTotal)
	})

	// P1-3c：同一次回调修改 System (+1) 并追加 User (+80) -> EstimatedTotal=482。
	t.Run("single_callback_edits_system_and_appends_user", func(t *testing.T) {
		var got *model.ContextWindowUsage
		pBoth := &funcBeforeModelPlugin{
			name: "p_both",
			fn: func(req *model.Request) {
				req.Messages[0].Content += "!"
				req.Messages = append(req.Messages, model.NewUserMessage(strings.Repeat("w", 80)))
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction(strings.Repeat("i", 400)), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pBoth))
		evCh, err := r.Run(ctx, "u1", "s-both", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 482, got.EstimatedTotal)
		require.Equal(t, 400, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
		require.Equal(t, 81, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// P1-3d：删除通过 WithInjectedContextMessages 注入的 400 字 System 消息 -> EstimatedTotal=2。
	t.Run("delete_injected_system_message", func(t *testing.T) {
		var got *model.ContextWindowUsage
		cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			// 删除 index 1 的 400 字注入 System 消息。
			args.Request.Messages = append(args.Request.Messages[:1], args.Request.Messages[2:]...)
			return nil, nil
		})
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}), llmagent.WithModelCallbacks(cb))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-delsys", model.NewUserMessage("U"),
			agent.WithInjectedContextMessages([]model.Message{model.NewSystemMessage(strings.Repeat("k", 400))}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, 2, got.EstimatedTotal)
	})

	// P2-1：Hedge 嵌套 Failover，第一路空 partial 后报错，第二路 4096 获胜 -> ContextWindow=4096。
	t.Run("hedge_with_failover_selects_winning_leaf_window", func(t *testing.T) {
		var got *model.ContextWindowUsage
		fo1, err := failover.New(failover.WithCandidates(&emptyPartialThenErrorModel{name: "bad-16k", contextWindow: 16384}))
		require.NoError(t, err)
		fo2, err := failover.New(failover.WithCandidates(&exactEchoPromptTokensModel{name: "good-4k", contextWindow: 4096}))
		require.NoError(t, err)
		hm, err := hedge.New(hedge.WithCandidates(fo1, fo2))
		require.NoError(t, err)

		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(hm))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-hedge", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, "good-4k", got.ModelName)
		require.Equal(t, 4096, got.ContextWindow)
	})

	// P2-2：自定义 IterModel 裁剪为 2 后无 Usage 返回并在 defer 中恢复原 req.Messages -> Tailored=true, EstimatedTotal=2。
	t.Run("defer_restoring_iter_model_preserves_tailored_snapshot", func(t *testing.T) {
		var got *model.ContextWindowUsage
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&deferRestoreIterModel{name: "iter-m", contextWindow: 8192}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-defer", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage(strings.Repeat("x", 200)),
				model.NewAssistantMessage(strings.Repeat("y", 200)),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(partsCounter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.True(t, got.Tailored)
		require.Equal(t, 2, got.EstimatedTotal)
	})
}
