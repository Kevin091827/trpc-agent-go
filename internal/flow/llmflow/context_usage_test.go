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
