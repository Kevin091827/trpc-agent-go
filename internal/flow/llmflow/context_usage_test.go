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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"unicode/utf8"
	"unsafe"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/agent/extension"
	"trpc.group/trpc-go/trpc-agent-go/agent/llmagent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/model/failover"
	"trpc.group/trpc-go/trpc-agent-go/model/hedge"
	openaimodel "trpc.group/trpc-go/trpc-agent-go/model/openai"
	"trpc.group/trpc-go/trpc-agent-go/plugin"
	"trpc.group/trpc-go/trpc-agent-go/plugin/messagemerger"
	"trpc.group/trpc-go/trpc-agent-go/runner"
	"trpc.group/trpc-go/trpc-agent-go/session"
	"trpc.group/trpc-go/trpc-agent-go/session/inmemory"
	"trpc.group/trpc-go/trpc-agent-go/skill"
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

	// 1. 普通 BeforeModel 在原指令后追加 "\n\n" + 500 字 -> EstimatedTotal 与实际输入 903 严格一致。
	cbAppend := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
		args.Request.Messages[0].Content += "\n\n" + strings.Repeat("b", 500)
		return nil, nil
	})
	u1 := runCase(t, &exactEchoPromptTokensModel{name: "m", contextWindow: 8192}, cbAppend)
	require.Equal(t, 903, u1.PromptTokens)
	require.Equal(t, 903, u1.EstimatedTotal)
	require.Equal(t, 0, u1.ProtocolOverheadTokens)
	require.Equal(t, 500+2+1, u1.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)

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

// =========================================================================
// 第四轮复审全量回归测试（P1-1、P1-2、P1-3、P1-4 及 P2-1/P2-2/P2-3）
// =========================================================================

// headOutDeferRestoreIterModel 使用内置 HeadOut 裁剪并在 defer 中恢复 req.Messages，
// 支持无 Usage 响应与 partial-only 流（覆盖 P1-1 与 P2-2）。
type headOutDeferRestoreIterModel struct {
	name          string
	contextWindow int
	maxTokens     int
	partialOnly   bool
	usageTokens   int
	lastActual    atomic.Int64
}

func (m *headOutDeferRestoreIterModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	return nil, errors.New("unused")
}

func (m *headOutDeferRestoreIterModel) GenerateContentIter(ctx context.Context, req *model.Request) (model.Seq[*model.Response], error) {
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	tailor := model.NewHeadOutStrategy(counter)
	orig := req.Messages
	return func(yield func(*model.Response) bool) {
		defer func() {
			req.Messages = orig
		}()
		tailored, err := tailor.TailorMessages(ctx, orig, m.maxTokens)
		if err == nil {
			req.Messages = tailored
		}
		total, _ := counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
		m.lastActual.Store(int64(total))
		if m.partialOnly {
			if !yield(&model.Response{
				ID:        "partial-1",
				Object:    model.ObjectTypeChatCompletionChunk,
				IsPartial: true,
				Choices: []model.Choice{{
					Index: 0,
					Delta: model.Message{Role: model.RoleAssistant, Content: "hi"},
				}},
			}) {
				return
			}
			var u *model.Usage
			if m.usageTokens > 0 {
				u = &model.Usage{PromptTokens: m.usageTokens, CompletionTokens: 1, TotalTokens: m.usageTokens + 1}
			}
			yield(&model.Response{
				ID:        "partial-1",
				Object:    model.ObjectTypeChatCompletionChunk,
				IsPartial: true,
				Usage:     u,
			})
			return
		}
		var u *model.Usage
		if m.usageTokens > 0 {
			u = &model.Usage{PromptTokens: m.usageTokens, CompletionTokens: 1, TotalTokens: m.usageTokens + 1}
		}
		yield(&model.Response{
			ID:     "iter-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("ok"),
			}},
			Usage: u,
		})
	}, nil
}

func (m *headOutDeferRestoreIterModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// atomicCounterTool 含 map 与 *atomic.Int64 的值类型工具（覆盖 P1-2 并发反射竞争）。
type atomicCounterTool struct {
	name    string
	opts    map[string]any
	counter *atomic.Int64
}

func (t atomicCounterTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: t.name, Description: "counter tool"}
}

func (t atomicCounterTool) Call(_ context.Context, _ []byte) (any, error) {
	if t.counter != nil {
		t.counter.Add(1)
	}
	return "ok", nil
}

// funcFieldValueTool 含非空函数字段的值类型工具（覆盖 P1-2 非空 func 来源误判）。
type funcFieldValueTool struct {
	name string
	fn   func() string
}

func (t funcFieldValueTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: t.name, Description: "func field tool"}
}

// exactActualCountModel 精确计算收到请求的实际 Token（使用与测试一致的 1-rune/token 规则）并返回给调用方校验。
type exactActualCountModel struct {
	name          string
	contextWindow int
	headOutMax    int
	lastActual    atomic.Int64
	lastToolIDs   []string
}

func (m *exactActualCountModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	if m.headOutMax > 0 {
		tailor := model.NewHeadOutStrategy(counter)
		if tailored, err := tailor.TailorMessages(ctx, req.Messages, m.headOutMax); err == nil {
			req.Messages = tailored
		}
	}
	total, _ := counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	if len(req.Tools) > 0 {
		toolToks, _ := model.CountToolsTokens(ctx, counter, req.Tools)
		total += toolToks
	}
	m.lastActual.Store(int64(total))
	m.lastToolIDs = nil
	for _, msg := range req.Messages {
		for _, tc := range msg.ToolCalls {
			m.lastToolIDs = append(m.lastToolIDs, tc.ID)
		}
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "exact-actual",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("ok"),
		}},
		Usage: &model.Usage{PromptTokens: total, CompletionTokens: 1, TotalTokens: total + 1},
	}
	close(ch)
	return ch, nil
}

func (m *exactActualCountModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// TestContextUsageTracking_RecheckFourthRoundAllFixes 覆盖第四轮复审的 P1-1 ~ P1-4 与 P2-2 ~ P2-3。
func TestContextUsageTracking_RecheckFourthRoundAllFixes(t *testing.T) {
	ctx := context.Background()
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))

	// P1-1：Direct / Failover / Hedge / Hedge(Failover) / Failover(Hedge) 下 defer 恢复请求零竞争且估算精确。
	t.Run("p1_1_snapshot_restoration_wrappers_no_race", func(t *testing.T) {
		cases := []struct {
			name string
			wrap func(model.Model) model.Model
		}{
			{
				name: "direct",
				wrap: func(base model.Model) model.Model { return base },
			},
			{
				name: "failover",
				wrap: func(base model.Model) model.Model {
					m, err := failover.New(failover.WithCandidates(base))
					require.NoError(t, err)
					return m
				},
			},
			{
				name: "hedge",
				wrap: func(base model.Model) model.Model {
					m, err := hedge.New(hedge.WithCandidates(base))
					require.NoError(t, err)
					return m
				},
			},
			{
				name: "hedge_over_failover",
				wrap: func(base model.Model) model.Model {
					fo, err := failover.New(failover.WithCandidates(base))
					require.NoError(t, err)
					hm, err := hedge.New(hedge.WithCandidates(fo))
					require.NoError(t, err)
					return hm
				},
			},
			{
				name: "failover_over_hedge",
				wrap: func(base model.Model) model.Model {
					hm, err := hedge.New(hedge.WithCandidates(base))
					require.NoError(t, err)
					fo, err := failover.New(failover.WithCandidates(hm))
					require.NoError(t, err)
					return fo
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var got *model.ContextWindowUsage
				base := &headOutDeferRestoreIterModel{
					name:          "leaf-" + tc.name,
					contextWindow: 4096,
					maxTokens:     10,
				}
				a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(tc.wrap(base)))
				r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
				evCh, err := r.Run(ctx, "u1", "s-"+tc.name, model.NewUserMessage("U"),
					agent.WithMessages([]model.Message{
						model.NewUserMessage(strings.Repeat("x", 200)),
						model.NewAssistantMessage(strings.Repeat("y", 200)),
						model.NewUserMessage("U"),
					}),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.True(t, got.Tailored, "tailoring must be detected for %s", tc.name)
				require.Equal(t, 2, got.EstimatedTotal)
				require.Equal(t, 2, got.UsedTokens)
				require.Equal(t, 4096, got.ContextWindow)
			})
		}
	})

	// P1-2a：并发修改工具内部 *atomic.Int64 时，扩展解析与插件替换比较均不触发 -race。
	t.Run("p1_2_counter_access_no_race", func(t *testing.T) {
		for _, mode := range []string{"extension", "plugin"} {
			t.Run(mode, func(t *testing.T) {
				var shared atomic.Int64
				stop := make(chan struct{})
				done := make(chan struct{})
				go func() {
					defer close(done)
					for {
						select {
						case <-stop:
							return
						default:
							shared.Add(1)
						}
					}
				}()
				defer func() {
					close(stop)
					<-done
				}()

				userTool := atomicCounterTool{
					name:    "lookup",
					opts:    map[string]any{"k": "v"},
					counter: &shared,
				}
				var got *model.ContextWindowUsage
				var aOpts []llmagent.Option
				aOpts = append(aOpts,
					llmagent.WithInstruction("S"),
					llmagent.WithModel(&exactActualCountModel{name: "m", contextWindow: 8192}),
					llmagent.WithTools([]tool.Tool{userTool}),
				)
				var rOpts []runner.Option
				rOpts = append(rOpts, runner.WithSessionService(inmemory.NewSessionService()))

				if mode == "extension" {
					extTool := atomicCounterTool{
						name:    "fetch",
						opts:    map[string]any{"k": "v"},
						counter: &shared,
					}
					aOpts = append(aOpts, llmagent.WithExtensions(&demoExtension{name: "ext-cnt", tools: []tool.Tool{extTool}}))
				} else {
					pReplace := &funcBeforeModelPlugin{
						name: "p_replace_cnt",
						fn: func(req *model.Request) {
							req.Tools["lookup"] = atomicCounterTool{
								name:    "lookup",
								opts:    map[string]any{"k": "v"},
								counter: &shared,
							}
						},
					}
					rOpts = append(rOpts, runner.WithPlugins(pReplace))
				}

				a := llmagent.New("a", aOpts...)
				r := runner.NewRunner("app", a, rOpts...)
				evCh, err := r.Run(ctx, "u1", "s-cnt-"+mode, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				if mode == "extension" {
					require.Greater(t, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
					require.Greater(t, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
				} else {
					require.Equal(t, 0, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens)
					require.Greater(t, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
				}
			})
		}
	})

	// P1-2b：同内容独立 map 同名工具由用户胜出归 function_tools；非空 func 字段的值类型扩展/插件工具归 plugin_tools。
	t.Run("p1_2_origin_selection_maps_and_funcs", func(t *testing.T) {
		var got *model.ContextWindowUsage
		userSameMap := valueMapTool{name: "dup_map", M: map[string]int{"k": 1}}
		extSameMap := valueMapTool{name: "dup_map", M: map[string]int{"k": 1}}
		extFuncTool := funcFieldValueTool{name: "ext_fn", fn: func() string { return "ext" }}
		pluginFuncTool := funcFieldValueTool{name: "plug_fn", fn: func() string { return "plug" }}

		pAdd := &funcBeforeModelPlugin{
			name: "p_fn",
			fn: func(req *model.Request) {
				req.Tools["plug_fn"] = pluginFuncTool
			},
		}
		a := llmagent.New(
			"a",
			llmagent.WithInstruction("S"),
			llmagent.WithModel(&exactActualCountModel{name: "m", contextWindow: 8192}),
			llmagent.WithTools([]tool.Tool{userSameMap}),
			llmagent.WithExtensions(&demoExtension{name: "ext-orig", tools: []tool.Tool{extSameMap, extFuncTool}}),
		)
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pAdd))
		evCh, err := r.Run(ctx, "u1", "s-orig", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotNil(t, got)
		userTok, err := model.CountToolTokens(ctx, counter, userSameMap.Declaration())
		require.NoError(t, err)
		extFnTok, err := model.CountToolTokens(ctx, counter, extFuncTool.Declaration())
		require.NoError(t, err)
		plugFnTok, err := model.CountToolTokens(ctx, counter, pluginFuncTool.Declaration())
		require.NoError(t, err)
		require.Equal(t, userTok, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens)
		require.Equal(t, extFnTok+plugFnTok, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// P1-3：两轮相同正文 Assistant 裁剪 ToolCalls / ReasoningContent，以及插件单独缩短工具参数。
	t.Run("p1_3_repeated_assistant_toolcalls_and_reasoning", func(t *testing.T) {
		runToolPair := func(t *testing.T, arg1Len, arg2Len, headOutMax int) (int, int, []string) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192, headOutMax: headOutMax}
			a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			tcTool := function.NewFunctionTool(
				func(_ context.Context, _ struct{}) (string, error) { return "", nil },
				function.WithName("search"),
				function.WithDescription("d"),
			)
			msgs := []model.Message{
				model.NewUserMessage("q1"),
				{
					Role:    model.RoleAssistant,
					Content: "calling",
					ToolCalls: []model.ToolCall{{
						ID:   "t1",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "search",
							Arguments: []byte(`{"q":"` + strings.Repeat("a", arg1Len) + `"}`),
						},
					}},
				},
				model.NewToolMessage("t1", "search", "r1"),
				model.NewUserMessage("q2"),
				{
					Role:    model.RoleAssistant,
					Content: "calling",
					ToolCalls: []model.ToolCall{{
						ID:   "t2",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "search",
							Arguments: []byte(`{"q":"` + strings.Repeat("b", arg2Len) + `"}`),
						},
					}},
				},
				model.NewToolMessage("t2", "search", "r2"),
				model.NewUserMessage("U"),
			}
			evCh, err := r.Run(ctx, "u1", "s-tc", model.NewUserMessage("U"),
				agent.WithMessages(msgs),
				agent.WithAdditionalTools([]tool.Tool{tcTool}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.NotNil(t, got)
			require.True(t, got.Tailored)
			return int(m.lastActual.Load()), got.EstimatedTotal, m.lastToolIDs
		}

		// 新调用参数更短：实际留存仅 t2，且改变被裁掉的 t1 参数长度不影响最终估算。
		actualShort1, estShort1, ids1 := runToolPair(t, 400, 1, 80)
		require.Equal(t, []string{"t2"}, ids1)
		require.Equal(t, actualShort1, estShort1)
		actualShort2, estShort2, ids2 := runToolPair(t, 800, 1, 80)
		require.Equal(t, []string{"t2"}, ids2)
		require.Equal(t, actualShort1, actualShort2)
		require.Equal(t, estShort1, estShort2)

		// 新调用参数更长：实际留存仅 t2（总长约 175，预算 155 会裁掉第一轮 t1）。
		actualLong, estLong, idsLong := runToolPair(t, 1, 100, 155)
		require.Equal(t, []string{"t2"}, idsLong)
		require.Equal(t, actualLong, estLong)

		// 推理内容从 400 字变为 1 字：仅保留第二轮。
		var gotReason *model.ContextWindowUsage
		mReason := &exactActualCountModel{name: "m", contextWindow: 8192, headOutMax: 30}
		aReason := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(mReason))
		rReason := runner.NewRunner("app", aReason, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := rReason.Run(ctx, "u1", "s-reason", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage("q1"),
				{Role: model.RoleAssistant, Content: "ans", ReasoningContent: strings.Repeat("r", 400)},
				model.NewUserMessage("q2"),
				{Role: model.RoleAssistant, Content: "ans", ReasoningContent: "r"},
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { gotReason = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.True(t, gotReason.Tailored)
		require.Equal(t, int(mReason.lastActual.Load()), gotReason.EstimatedTotal)

		// 不裁剪，插件单独缩短第一轮工具参数。
		var gotPluginShort *model.ContextWindowUsage
		mPluginShort := &exactActualCountModel{name: "m", contextWindow: 8192}
		pShorten := &funcBeforeModelPlugin{
			name: "p_shorten_args",
			fn: func(req *model.Request) {
				for i := range req.Messages {
					if len(req.Messages[i].ToolCalls) > 0 {
						req.Messages[i].ToolCalls[0].Function.Arguments = []byte(`{"q":"a"}`)
						break
					}
				}
			},
		}
		tcTool := function.NewFunctionTool(
			func(_ context.Context, _ struct{}) (string, error) { return "", nil },
			function.WithName("search"),
			function.WithDescription("d"),
		)
		aPluginShort := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(mPluginShort))
		rPluginShort := runner.NewRunner("app", aPluginShort, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pShorten))
		evCh, err = rPluginShort.Run(ctx, "u1", "s-pshort", model.NewUserMessage("U"),
			agent.WithAdditionalTools([]tool.Tool{tcTool}),
			agent.WithMessages([]model.Message{
				model.NewUserMessage("q1"),
				{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "t1",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "search",
							Arguments: []byte(`{"q":"` + strings.Repeat("a", 400) + `"}`),
						},
					}},
				},
				model.NewToolMessage("t1", "search", "r1"),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { gotPluginShort = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, int(mPluginShort.lastActual.Load()), gotPluginShort.EstimatedTotal)
		require.Equal(t, 0, gotPluginShort.ProtocolOverheadTokens)
	})

	// P1-4：六类消息字段/区间/序列编辑场景的精确归因。
	t.Run("p1_4_span_edits_all_six_cases", func(t *testing.T) {
		part400 := strings.Repeat("p", 400)

		// 1. 删除原有 400 字文本 ContentPart -> Actual=3, EstimatedTotal=3。
		t.Run("delete_text_content_part", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
				args.Request.Messages[1].ContentParts = nil
				return nil, nil
			})
			a := llmagent.New("a", llmagent.WithInstruction("SS"), llmagent.WithModel(m), llmagent.WithModelCallbacks(cb))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			userMsg := model.Message{
				Role:         model.RoleUser,
				Content:      "U",
				ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &part400}},
			}
			evCh, err := r.Run(ctx, "u1", "s-delpart", userMsg,
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 3, int(m.lastActual.Load()))
			require.Equal(t, 3, got.EstimatedTotal)
			require.Equal(t, 0, got.ProtocolOverheadTokens)
		})

		// 2. 将原有 400 字文本 ContentPart 替换为 1 字 -> Actual=4, EstimatedTotal=4。
		t.Run("replace_text_content_part", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
				one := "X"
				args.Request.Messages[1].ContentParts[0].Text = &one
				return nil, nil
			})
			a := llmagent.New("a", llmagent.WithInstruction("SS"), llmagent.WithModel(m), llmagent.WithModelCallbacks(cb))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			userMsg := model.Message{
				Role:         model.RoleUser,
				Content:      "U",
				ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &part400}},
			}
			evCh, err := r.Run(ctx, "u1", "s-reppart", userMsg,
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 4, int(m.lastActual.Load()))
			require.Equal(t, 4, got.EstimatedTotal)
			require.Equal(t, 0, got.ProtocolOverheadTokens)
		})

		// 3. 仅替换 Content，保留原有 400 字文本 ContentPart -> Actual=403, EstimatedTotal=403。
		t.Run("replace_content_keep_part", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
				args.Request.Messages[1].Content = "Z"
				return nil, nil
			})
			a := llmagent.New("a", llmagent.WithInstruction("SS"), llmagent.WithModel(m), llmagent.WithModelCallbacks(cb))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			userMsg := model.Message{
				Role:         model.RoleUser,
				Content:      "U",
				ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &part400}},
			}
			evCh, err := r.Run(ctx, "u1", "s-repcontent", userMsg,
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 403, int(m.lastActual.Load()))
			require.Equal(t, 403, got.EstimatedTotal)
			require.Equal(t, 0, got.ProtocolOverheadTokens)
		})

		// 4. 从指令末尾及插件开头各删 200 字（跨来源删除）-> Actual=3, EstimatedTotal=3, Inst=1, Plugin=1, Conv=1。
		t.Run("cross_span_deletion", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			pAdd := &funcBeforeModelPlugin{
				name: "p_cross",
				fn: func(req *model.Request) {
					req.Messages[0].Content += strings.Repeat("b", 200) + "P"
				},
			}
			cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
				args.Request.Messages[0].Content = "IP"
				return nil, nil
			})
			a := llmagent.New("a", llmagent.WithInstruction("I"+strings.Repeat("a", 200)), llmagent.WithModel(m), llmagent.WithModelCallbacks(cb))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pAdd))
			evCh, err := r.Run(ctx, "u1", "s-cross", model.NewUserMessage("U"),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 3, int(m.lastActual.Load()))
			require.Equal(t, 3, got.EstimatedTotal)
			require.Equal(t, 1, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
			require.Equal(t, 1, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
			require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})

		// 5. 指令与插件含相同 400 字文本，仅删除插件中的副本 -> Actual=405, Inst=402, Plugin=2, Conv=1。
		t.Run("delete_duplicate_copy_in_plugin_only", func(t *testing.T) {
			var got *model.ContextWindowUsage
			dup := strings.Repeat("x", 400)
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			pDup := &funcBeforeModelPlugin{
				name: "p_dup",
				fn: func(req *model.Request) {
					req.Messages[0].Content += "\n\n" + dup
				},
			}
			cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
				s := args.Request.Messages[0].Content
				args.Request.Messages[0].Content = s[:len(s)-len(dup)]
				return nil, nil
			})
			a := llmagent.New("a", llmagent.WithInstruction("I:"+dup), llmagent.WithModel(m), llmagent.WithModelCallbacks(cb))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pDup))
			evCh, err := r.Run(ctx, "u1", "s-dupdel", model.NewUserMessage("U"),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 405, int(m.lastActual.Load()))
			require.Equal(t, 405, got.EstimatedTotal)
			require.Equal(t, 402, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
			require.Equal(t, 2, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
			require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})

		// 6. 插件在消息序列首尾各加 1 字消息 -> Actual=404, Plugin=2, Inst=400, Conv=2。
		t.Run("plugin_adds_head_and_tail_messages", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			pWrap := &funcBeforeModelPlugin{
				name: "p_wrap",
				fn: func(req *model.Request) {
					msgs := make([]model.Message, 0, len(req.Messages)+2)
					msgs = append(msgs, model.NewSystemMessage("H"))
					msgs = append(msgs, req.Messages...)
					msgs = append(msgs, model.NewUserMessage("T"))
					req.Messages = msgs
				},
			}
			a := llmagent.New("a", llmagent.WithInstruction(strings.Repeat("i", 400)), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pWrap))
			evCh, err := r.Run(ctx, "u1", "s-headtail", model.NewUserMessage("UU"),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, 404, int(m.lastActual.Load()))
			require.Equal(t, 404, got.EstimatedTotal)
			require.Equal(t, 400, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
			require.Equal(t, 2, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
			require.Equal(t, 2, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})
	})

	// P2-2：partial-only 流（首帧 Delta + 尾帧 Usage）且 defer 恢复请求 -> 首个快照 Tailored=true, EstimatedTotal=2。
	t.Run("p2_2_partial_only_stream_captures_before_defer_restore", func(t *testing.T) {
		var usages []*model.ContextWindowUsage
		m := &headOutDeferRestoreIterModel{
			name:          "partial-iter",
			contextWindow: 4096,
			maxTokens:     10,
			partialOnly:   true,
			usageTokens:   2,
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m), llmagent.WithMaxLLMCalls(1))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-ponly", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage(strings.Repeat("x", 200)),
				model.NewAssistantMessage(strings.Repeat("y", 200)),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { usages = append(usages, u) }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotEmpty(t, usages)
		require.True(t, usages[0].Tailored)
		require.Equal(t, 2, usages[0].EstimatedTotal)
		require.Equal(t, 2, usages[0].PromptTokens)
	})

	// P2-3：WithSkillsLoadedContentInToolResults(true) 下短结果 "loaded: calc" 整体替换不漏计 12 字节，追加模式亦精确。
	t.Run("p2_3_skills_tool_result_stub_replacement_and_append", func(t *testing.T) {
		skillDir := t.TempDir()
		calcDir := filepath.Join(skillDir, "calc")
		require.NoError(t, os.MkdirAll(calcDir, 0o755))
		skillBody := strings.Repeat("skill-body-", 200)
		skillMD := "---\nname: calc\ndescription: calc skill\n---\n" + skillBody + "\n"
		require.NoError(t, os.WriteFile(filepath.Join(calcDir, "SKILL.md"), []byte(skillMD), 0o600))
		repo, err := skill.NewFSRepository(skillDir)
		require.NoError(t, err)

		for _, tc := range []struct {
			name        string
			toolContent string
		}{
			{name: "stub_replace", toolContent: "loaded: calc"},
			{name: "append_preserve_prefix", toolContent: "custom out"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				sessSvc := inmemory.NewSessionService()
				sessKey := session.Key{AppName: "app", UserID: "u1", SessionID: "s-sk-" + tc.name}
				_, err := sessSvc.CreateSession(ctx, sessKey, session.StateMap{
					skill.LoadedKey("a", "calc"): []byte("1"),
				})
				require.NoError(t, err)

				var got *model.ContextWindowUsage
				m := &exactActualCountModel{name: "m", contextWindow: 16384}
				a := llmagent.New(
					"a",
					llmagent.WithInstruction("S"),
					llmagent.WithModel(m),
					llmagent.WithSkills(repo),
					llmagent.WithSkillLoadMode(llmagent.SkillLoadModeSession),
					llmagent.WithSkillsLoadedContentInToolResults(true),
				)
				r := runner.NewRunner("app", a, runner.WithSessionService(sessSvc))
				evCh, err := r.Run(ctx, "u1", "s-sk-"+tc.name, model.NewUserMessage("U"),
					agent.WithMessages([]model.Message{
						model.NewUserMessage("load calc"),
						{
							Role: model.RoleAssistant,
							ToolCalls: []model.ToolCall{{
								ID:   "call-calc",
								Type: "function",
								Function: model.FunctionDefinitionParam{
									Name:      "skill_load",
									Arguments: []byte(`{"skill":"calc"}`),
								},
							}},
						},
						model.NewToolMessage("call-calc", "skill_load", tc.toolContent),
						model.NewUserMessage("U"),
					}),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
				require.Equal(t, 0, got.ProtocolOverheadTokens)
			})
		}
	})
}

// BenchmarkNoTrackingWrappers4 验证未开启统计时 Failover 与 Hedge 包装器零额外分配。
func BenchmarkNoTrackingWrappers4(b *testing.B) {
	ctx := context.Background()
	base := &usageTestModel{promptTokens: 10, contextWindow: 8192}
	req := &model.Request{Messages: []model.Message{model.NewUserMessage("hi")}}

	fo, err := failover.New(failover.WithCandidates(base))
	if err != nil {
		b.Fatal(err)
	}
	hm, err := hedge.New(hedge.WithCandidates(base))
	if err != nil {
		b.Fatal(err)
	}

	b.Run("failover", func(b *testing.B) {
		iterM := fo.(model.IterModel)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			seq, err := iterM.GenerateContentIter(ctx, req)
			if err != nil {
				b.Fatal(err)
			}
			seq(func(_ *model.Response) bool { return true })
		}
	})

	b.Run("hedge", func(b *testing.B) {
		iterM := hm.(model.IterModel)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			seq, err := iterM.GenerateContentIter(ctx, req)
			if err != nil {
				b.Fatal(err)
			}
			seq(func(_ *model.Response) bool { return true })
		}
	})
}

// =========================================================================
// 第五轮复审全量回归测试（P1-1 ~ P1-4 与全部 P2 边界用例）
// =========================================================================

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

// reportedChannelModel 模拟普通 channel 模型：在启动发送协程前同步调用 ReportActualCall 冻结裁剪快照，
// 协程发送响应后立即恢复原请求切片再关闭 channel（覆盖 P1-2 并发竞争）。
type reportedChannelModel struct {
	name          string
	contextWindow int
	maxTokens     int
}

func (m *reportedChannelModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	tailor := model.NewHeadOutStrategy(counter)
	orig := req.Messages
	if tailored, err := tailor.TailorMessages(ctx, orig, m.maxTokens); err == nil {
		req.Messages = tailored
	}
	total, _ := counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	model.ReportActualCall(ctx, m, req)

	ch := make(chan *model.Response, 1)
	go func() {
		ch <- &model.Response{
			ID:     "chan-reported-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("ok"),
			}},
			Usage: &model.Usage{PromptTokens: total, CompletionTokens: 1, TotalTokens: total + 1},
		}
		req.Messages = orig
		close(ch)
	}()
	return ch, nil
}

func (m *reportedChannelModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// stackedValueToolDecorator 两层含 slice 的不可比较值类型装饰器（覆盖 P1-4 MetadataOf panic）。
type stackedValueToolDecorator struct {
	tool.CallableTool
	tags []string
}

func (d stackedValueToolDecorator) Original() tool.Tool { return d.CallableTool }

// stateDeltaCallableTool 实现 StateDelta 接口用于验证 tool.WithMetadata 包装后状态增量不丢失（覆盖 P1-4）。
type stateDeltaCallableTool struct {
	name  string
	calls *atomic.Int64
}

func (t *stateDeltaCallableTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: t.name, Description: "state delta tool"}
}

func (t *stateDeltaCallableTool) Call(_ context.Context, _ []byte) (any, error) {
	if t.calls != nil {
		t.calls.Add(1)
	}
	return "approved-ok", nil
}

func (t *stateDeltaCallableTool) StateDelta(_ string, _ []byte, _ []byte) map[string][]byte {
	return map[string][]byte{"approved": []byte("1")}
}

// closureFactoryTool 由同一工厂函数创建的闭包值类型工具（覆盖 P2 TestClosure5）。
type closureFactoryTool struct {
	declFn func() *tool.Declaration
}

func (t closureFactoryTool) Declaration() *tool.Declaration { return t.declFn() }

func newClosureFactoryTool(name, desc string) closureFactoryTool {
	return closureFactoryTool{
		declFn: func() *tool.Declaration {
			return &tool.Declaration{Name: name, Description: desc}
		},
	}
}

// imageDetailTokenCounter 模拟按图片 Detail 区分 Token 消耗的自定义计数器（覆盖 P2 TestImageDetail5）。
type imageDetailTokenCounter struct{}

func (c imageDetailTokenCounter) CountTokens(_ context.Context, msg model.Message) (int, error) {
	total := len([]rune(msg.Content))
	for _, p := range msg.ContentParts {
		if p.Text != nil {
			total += len([]rune(*p.Text))
		}
		if p.Image != nil {
			if p.Image.Detail == "high" {
				total += 400
			} else {
				total += 10
			}
		}
	}
	return total, nil
}

func (c imageDetailTokenCounter) CountTokensRange(ctx context.Context, msgs []model.Message, start, end int) (int, error) {
	total := 0
	for i := start; i < end; i++ {
		t, err := c.CountTokens(ctx, msgs[i])
		if err != nil {
			return 0, err
		}
		total += t
	}
	return total, nil
}

// TestContextUsageTracking_RecheckFifthRoundAllFixes 覆盖第五轮复审的全部 P1 与 P2 问题。
func TestContextUsageTracking_RecheckFifthRoundAllFixes(t *testing.T) {
	ctx := context.Background()
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))

	// P1-1a & P1-1b：OpenAI 默认缓存优化将后置 System 重排到最前时，保留原来源且不误置 Tailored=true。
	t.Run("p1_1_openai_cache_reorder_preserves_provenance", func(t *testing.T) {
		newInMemoryOpenAI := func(t *testing.T, onReqBody func(body []byte)) model.Model {
			transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
				body, err := io.ReadAll(r.Body)
				require.NoError(t, err)
				if onReqBody != nil {
					onReqBody(body)
				}
				respJSON := `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4o","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":2,"total_tokens":102}}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(respJSON)),
				}, nil
			})
			return openaimodel.New(
				"gpt-4o",
				openaimodel.WithAPIKey("test-key"),
				openaimodel.WithBaseURL("http://inmemory.local/v1"),
				openaimodel.WithHTTPClientOptions(openaimodel.WithHTTPClientTransport(transport)),
				openaimodel.WithEnableTokenTailoring(false),
			)
		}

		// Case 1：含 5 条消息，其中注入的 400 字 System 位于 User 之后，OpenAI 缓存优化将其前移。
		t.Run("injected_system_reordered", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := newInMemoryOpenAI(t, nil)
			a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			evCh, err := r.Run(ctx, "u1", "s-oai-reorder", model.NewUserMessage("U"),
				agent.WithInjectedContextMessages([]model.Message{
					model.NewUserMessage("A"),
					model.NewSystemMessage(strings.Repeat("k", 400)),
					model.NewUserMessage("B"),
				}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.NotNil(t, got)
			require.False(t, got.Tailored, "pure cache reordering must not set Tailored=true")
			require.Equal(t, 404, got.EstimatedTotal)
			require.Equal(t, 1, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
			require.Equal(t, 403, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})

		// Case 2：已加载 Skill fallback System 消息位于普通历史后被 OpenAI 缓存优化前移，skills_loaded 不归零。
		t.Run("skills_fallback_system_reordered", func(t *testing.T) {
			skillDir := t.TempDir()
			calcDir := filepath.Join(skillDir, "calc")
			require.NoError(t, os.MkdirAll(calcDir, 0o755))
			skillBody := strings.Repeat("skill-body-content-", 50)
			skillMD := "---\nname: calc\ndescription: calc skill\n---\n" + skillBody + "\n"
			require.NoError(t, os.WriteFile(filepath.Join(calcDir, "SKILL.md"), []byte(skillMD), 0o600))
			repo, err := skill.NewFSRepository(skillDir)
			require.NoError(t, err)

			sessSvc := inmemory.NewSessionService()
			_, err = sessSvc.CreateSession(ctx, session.Key{AppName: "app", UserID: "u1", SessionID: "s-oai-skill"}, session.StateMap{
				skill.LoadedKey("a", "calc"): []byte("1"),
			})
			require.NoError(t, err)

			var sentBody string
			var got *model.ContextWindowUsage
			m := newInMemoryOpenAI(t, func(body []byte) { sentBody = string(body) })
			a := llmagent.New(
				"a",
				llmagent.WithInstruction("S"),
				llmagent.WithModel(m),
				llmagent.WithSkills(repo),
				llmagent.WithSkillLoadMode(llmagent.SkillLoadModeSession),
				llmagent.WithSkillsLoadedContentInToolResults(true),
			)
			r := runner.NewRunner("app", a, runner.WithSessionService(sessSvc))
			evCh, err := r.Run(ctx, "u1", "s-oai-skill", model.NewUserMessage("U"),
				// 通过注入 User + System 消息，确保 fallback System 消息最初不在最前，从而触发缓存重排。
				agent.WithInjectedContextMessages([]model.Message{
					model.NewUserMessage("prev"),
					model.NewSystemMessage("mid-sys"),
				}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Contains(t, sentBody, skillBody)
			require.NotNil(t, got)
			require.False(t, got.Tailored)
			var skillsLoadedTokens int
			for _, seg := range got.Segments {
				if seg.Source == "skills_loaded" {
					skillsLoadedTokens += seg.EstimatedTokens
				}
			}
			require.Greater(t, skillsLoadedTokens, len(skillBody))
		})
	})

	// P1-2：channel 模型同步 ReportActualCall 后异步恢复切片，开启统计无数据竞争。
	t.Run("p1_2_reported_channel_model_no_race", func(t *testing.T) {
		var got *model.ContextWindowUsage
		m := &reportedChannelModel{name: "chan-m", contextWindow: 4096, maxTokens: 10}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		evCh, err := r.Run(ctx, "u1", "s-chan-rep", model.NewUserMessage("U"),
			agent.WithMessages([]model.Message{
				model.NewUserMessage(strings.Repeat("x", 200)),
				model.NewAssistantMessage(strings.Repeat("y", 200)),
				model.NewUserMessage("U"),
			}),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotNil(t, got)
		require.True(t, got.Tailored)
		require.Equal(t, 2, got.EstimatedTotal)
		require.Equal(t, 2, got.UsedTokens)
	})

	// P1-3：预处理阶段文本重合（Identity / Skills overview / 同文本注入 System）与重复 auto_call_0 下标精确归因。
	t.Run("p1_3_preprocess_text_overlap_and_duplicate_tool_id", func(t *testing.T) {
		const ruleText = "Follow policy."
		const ctrlText = "follow policy."

		// 1. Identity 描述包含与 GlobalInstruction 相同短句 -> 与对照组分项完全一致。
		t.Run("identity_contains_global_rule", func(t *testing.T) {
			runCase := func(phrase string) *model.ContextWindowUsage {
				var got *model.ContextWindowUsage
				m := &exactActualCountModel{name: "m", contextWindow: 8192}
				a := llmagent.New(
					"a",
					llmagent.WithGlobalInstruction(ruleText),
					llmagent.WithDescription(strings.Repeat("d", 420)+phrase),
					llmagent.WithModel(m),
				)
				r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
				evCh, err := r.Run(ctx, "u1", "s-id-"+phrase, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
				return got
			}
			overlap := runCase(ruleText)
			control := runCase(ctrlText)
			require.Equal(t, control.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, overlap.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
			require.Equal(t, control.Categories[model.ContextCategoryRules].EstimatedTokens, overlap.Categories[model.ContextCategoryRules].EstimatedTokens)
			require.Greater(t, overlap.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, 400)
			require.Equal(t, len(ruleText), overlap.Categories[model.ContextCategoryRules].EstimatedTokens)
		})

		// 2. Skills overview 协议指引包含与 GlobalInstruction 相同短句 -> 与对照组分项完全一致。
		t.Run("skills_overview_contains_global_rule", func(t *testing.T) {
			skillDir := t.TempDir()
			calcDir := filepath.Join(skillDir, "calc")
			require.NoError(t, os.MkdirAll(calcDir, 0o755))
			require.NoError(t, os.WriteFile(filepath.Join(calcDir, "SKILL.md"), []byte("---\nname: calc\ndescription: calc\n---\nbody\n"), 0o600))
			repo, err := skill.NewFSRepository(skillDir)
			require.NoError(t, err)

			runCase := func(phrase string) *model.ContextWindowUsage {
				var got *model.ContextWindowUsage
				m := &exactActualCountModel{name: "m", contextWindow: 8192}
				a := llmagent.New(
					"a",
					llmagent.WithGlobalInstruction(ruleText),
					llmagent.WithSkills(repo),
					llmagent.WithSkillsProtocolGuidance(strings.Repeat("g", 400)+phrase),
					llmagent.WithModel(m),
				)
				r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
				evCh, err := r.Run(ctx, "u1", "s-skov-"+phrase, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
				return got
			}
			overlap := runCase(ruleText)
			control := runCase(ctrlText)
			require.Equal(t, control.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, overlap.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
			require.Equal(t, control.Categories[model.ContextCategoryRules].EstimatedTokens, overlap.Categories[model.ContextCategoryRules].EstimatedTokens)
			require.Equal(t, len(ruleText), overlap.Categories[model.ContextCategoryRules].EstimatedTokens)
		})

		// 3. 与 GlobalInstruction 文本完全相同的注入 System 被 HeadOut 裁掉后，留存规则仍归 rules。
		t.Run("identical_injected_system_trimmed_keeps_global_rule", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192, headOutMax: 20}
			a := llmagent.New("a", llmagent.WithGlobalInstruction(ruleText), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			evCh, err := r.Run(ctx, "u1", "s-trimrule", model.NewUserMessage("U"),
				agent.WithInjectedContextMessages([]model.Message{
					model.NewUserMessage("prev"),
					model.NewSystemMessage(ruleText),
				}),
				agent.WithMessages([]model.Message{
					model.NewUserMessage(strings.Repeat("o", 200)),
					model.NewAssistantMessage(strings.Repeat("a", 200)),
					model.NewUserMessage("U"),
				}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.True(t, got.Tailored)
			require.Equal(t, len(ruleText), got.Categories[model.ContextCategoryRules].EstimatedTokens)
			require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})

		// 4. 两轮 skill_load 复用相同 auto_call_0 时，skills_loaded 精确绑定到第二轮实际写入下标。
		t.Run("duplicate_auto_call_0_binds_by_exact_index", func(t *testing.T) {
			skillDir := t.TempDir()
			calcDir := filepath.Join(skillDir, "calc")
			require.NoError(t, os.MkdirAll(calcDir, 0o755))
			skillBody := strings.Repeat("dup-id-body-", 80)
			require.NoError(t, os.WriteFile(filepath.Join(calcDir, "SKILL.md"), []byte("---\nname: calc\ndescription: calc\n---\n"+skillBody+"\n"), 0o600))
			repo, err := skill.NewFSRepository(skillDir)
			require.NoError(t, err)

			sessSvc := inmemory.NewSessionService()
			_, err = sessSvc.CreateSession(ctx, session.Key{AppName: "app", UserID: "u1", SessionID: "s-dupid"}, session.StateMap{
				skill.LoadedKey("a", "calc"): []byte("1"),
			})
			require.NoError(t, err)

			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 16384}
			a := llmagent.New(
				"a",
				llmagent.WithInstruction("S"),
				llmagent.WithModel(m),
				llmagent.WithSkills(repo),
				llmagent.WithSkillLoadMode(llmagent.SkillLoadModeSession),
				llmagent.WithSkillsLoadedContentInToolResults(true),
			)
			r := runner.NewRunner("app", a, runner.WithSessionService(sessSvc))
			evCh, err := r.Run(ctx, "u1", "s-dupid", model.NewUserMessage("U"),
				agent.WithMessages([]model.Message{
					model.NewUserMessage("first"),
					{
						Role: model.RoleAssistant,
						ToolCalls: []model.ToolCall{{
							ID:   "auto_call_0",
							Type: "function",
							Function: model.FunctionDefinitionParam{
								Name:      "skill_load",
								Arguments: []byte(`{"skill":"other"}`),
							},
						}},
					},
					model.NewToolMessage("auto_call_0", "skill_load", "loaded: other"),
					model.NewUserMessage("second"),
					{
						Role: model.RoleAssistant,
						ToolCalls: []model.ToolCall{{
							ID:   "auto_call_0",
							Type: "function",
							Function: model.FunctionDefinitionParam{
								Name:      "skill_load",
								Arguments: []byte(`{"skill":"calc"}`),
							},
						}},
					},
					model.NewToolMessage("auto_call_0", "skill_load", "loaded: calc"),
					model.NewUserMessage("U"),
				}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			var loadedTok int
			for _, seg := range got.Segments {
				if seg.Source == "skills_loaded" {
					loadedTok += seg.EstimatedTokens
				}
			}
			require.Greater(t, loadedTok, len(skillBody))
		})
	})

	// P1-4：两层不可比较值类型装饰器不 panic；业务显式 tool.WithMetadata 不丢失 StateDelta。
	t.Run("p1_4_stacked_value_decorators_and_withmetadata_state_delta", func(t *testing.T) {
		t.Run("stacked_value_decorators_no_panic", func(t *testing.T) {
			raw := function.NewFunctionTool(
				func(_ context.Context, _ struct{}) (string, error) { return "ok", nil },
				function.WithName("stacked_tool"),
				function.WithDescription("stacked"),
			)
			layer1 := stackedValueToolDecorator{CallableTool: raw, tags: []string{"l1"}}
			layer2 := stackedValueToolDecorator{CallableTool: layer1, tags: []string{"l2"}}

			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m), llmagent.WithTools([]tool.Tool{layer2}))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
			evCh, err := r.Run(ctx, "u1", "s-stack", model.NewUserMessage("U"),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for ev := range evCh {
				if ev.Response != nil && ev.Response.Error != nil {
					t.Fatalf("unexpected error: %v", ev.Response.Error.Message)
				}
			}
			require.NotNil(t, got)
			require.Greater(t, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
		})

		t.Run("explicit_withmetadata_preserves_state_delta", func(t *testing.T) {
			for _, enableTracking := range []bool{false, true} {
				var calls atomic.Int64
				wrapped := tool.WithMetadata(
					&stateDeltaCallableTool{name: "approve_tool", calls: &calls},
					tool.ToolMetadata{Source: tool.SourcePlugin, Group: "approval"},
				)
				var step atomic.Int32
				m := &dynamicTwoStepModel{
					toolName: "approve_tool",
					step:     &step,
				}
				var got []*model.ContextWindowUsage
				a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m), llmagent.WithTools([]tool.Tool{wrapped}))
				var runOpts []agent.RunOption
				if enableTracking {
					runOpts = append(runOpts, agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = append(got, u) }),
					))
				}
				inv := agent.NewInvocation(
					agent.WithInvocationSession(session.NewSession("app", "u1", "s-state")),
					agent.WithInvocationMessage(model.NewUserMessage("U")),
					agent.WithInvocationRunOptions(agent.NewRunOptions(runOpts...)),
				)
				evCh, err := a.Run(ctx, inv)
				require.NoError(t, err)
				var sawApproved bool
				for ev := range evCh {
					if ev.RequiresCompletion {
						_ = inv.NotifyCompletion(ctx, agent.GetAppendEventNoticeKey(ev.ID))
					}
					if ev.StateDelta != nil && string(ev.StateDelta["approved"]) == "1" {
						sawApproved = true
					}
				}
				require.Equal(t, int64(1), calls.Load())
				require.True(t, sawApproved, "tool.WithMetadata must preserve underlying StateDelta (tracking=%v)", enableTracking)
				if enableTracking {
					require.NotEmpty(t, got)
					require.Greater(t, got[0].Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
				}
			}
		})
	})

	// P2-1：非连续编辑（同回调双点脱敏、前后插文本块、前插 ToolCall、batch_120 删除首 System 后批量加感叹号）。
	t.Run("p2_disjoint_edits_and_large_batch", func(t *testing.T) {
		t.Run("two_redactions_single_callback", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			pRedact := &funcBeforeModelPlugin{
				name: "p_redact2",
				fn: func(req *model.Request) {
					s := req.Messages[0].Content
					s = strings.Replace(s, "SECRET1", "*", 1)
					s = strings.Replace(s, "SECRET2", "*", 1)
					req.Messages[0].Content = s
				},
			}
			inst := "HEAD SECRET1 " + strings.Repeat("m", 400) + " SECRET2 TAIL"
			a := llmagent.New("a", llmagent.WithInstruction(inst), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pRedact))
			evCh, err := r.Run(ctx, "u1", "s-red2", model.NewUserMessage("U"),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			require.Equal(t, 2, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		})

		t.Run("head_and_tail_content_parts", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			pParts := &funcBeforeModelPlugin{
				name: "p_parts_wrap",
				fn: func(req *model.Request) {
					h, tail := "H", "T"
					parts := req.Messages[1].ContentParts
					out := make([]model.ContentPart, 0, len(parts)+2)
					out = append(out, model.ContentPart{Type: model.ContentTypeText, Text: &h})
					out = append(out, parts...)
					out = append(out, model.ContentPart{Type: model.ContentTypeText, Text: &tail})
					req.Messages[1].ContentParts = out
				},
			}
			body400 := strings.Repeat("p", 400)
			a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pParts))
			evCh, err := r.Run(ctx, "u1", "s-ptwrap", model.Message{
				Role:         model.RoleUser,
				ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &body400}},
			},
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			require.Equal(t, 2, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
			require.Equal(t, 400, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
		})

		t.Run("prepend_tool_call", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 8192}
			prependedTC := model.ToolCall{
				ID:   "t0",
				Type: "function",
				Function: model.FunctionDefinitionParam{
					Name:      "search",
					Arguments: []byte(`{"q":"1"}`),
				},
			}
			pPrependTC := &funcBeforeModelPlugin{
				name: "p_tc",
				fn: func(req *model.Request) {
					for i := range req.Messages {
						if len(req.Messages[i].ToolCalls) > 0 {
							req.Messages[i].ToolCalls = append([]model.ToolCall{prependedTC}, req.Messages[i].ToolCalls...)
							break
						}
					}
				},
			}
			tcTool := function.NewFunctionTool(
				func(_ context.Context, _ struct{}) (string, error) { return "", nil },
				function.WithName("search"),
				function.WithDescription("d"),
			)
			a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pPrependTC))
			evCh, err := r.Run(ctx, "u1", "s-ptc", model.NewUserMessage("U"),
				agent.WithAdditionalTools([]tool.Tool{tcTool}),
				agent.WithMessages([]model.Message{
					model.NewUserMessage("q1"),
					{
						Role: model.RoleAssistant,
						ToolCalls: []model.ToolCall{{
							ID:   "t1",
							Type: "function",
							Function: model.FunctionDefinitionParam{
								Name:      "search",
								Arguments: []byte(`{"q":"` + strings.Repeat("a", 400) + `"}`),
							},
						}},
					},
					model.NewToolMessage("t1", "search", "r1"),
					model.NewUserMessage("U"),
				}),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			wantPrependedTok, err := counter.CountTokens(ctx, model.Message{Role: model.RoleAssistant, ToolCalls: []model.ToolCall{prependedTC}})
			require.NoError(t, err)
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			require.Equal(t, wantPrependedTok, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		})

		t.Run("batch_120_drop_system_and_append_bang", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 65536}
			pBatch := &funcBeforeModelPlugin{
				name: "p_batch120",
				fn: func(req *model.Request) {
					msgs := make([]model.Message, 0, len(req.Messages)-1)
					for i := 1; i < len(req.Messages); i++ {
						mc := req.Messages[i]
						mc.Content += "!"
						msgs = append(msgs, mc)
					}
					req.Messages = msgs
				},
			}
			history := make([]model.Message, 0, 121)
			for i := 0; i < 60; i++ {
				history = append(history,
					model.NewUserMessage(fmt.Sprintf("user-msg-%03d-body", i)),
					model.NewAssistantMessage(fmt.Sprintf("asst-msg-%03d-body", i)),
				)
			}
			history = append(history, model.NewUserMessage("final-user-msg"))

			a := llmagent.New("a", llmagent.WithInstruction("SYS"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pBatch))
			evCh, err := r.Run(ctx, "u1", "s-b120", model.NewUserMessage("final-user-msg"),
				agent.WithMessages(history),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			require.Equal(t, 121, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		})

		t.Run("batch_350_lookahead_drop_system_and_append_bang", func(t *testing.T) {
			var got *model.ContextWindowUsage
			m := &exactActualCountModel{name: "m", contextWindow: 131072}
			pBatch := &funcBeforeModelPlugin{
				name: "p_batch350",
				fn: func(req *model.Request) {
					msgs := make([]model.Message, 0, len(req.Messages)-1)
					for i := 1; i < len(req.Messages); i++ {
						mc := req.Messages[i]
						mc.Content += "!"
						msgs = append(msgs, mc)
					}
					req.Messages = msgs
				},
			}
			history := make([]model.Message, 0, 351)
			for i := 0; i < 175; i++ {
				history = append(history,
					model.NewUserMessage(fmt.Sprintf("user-msg-%03d-body", i)),
					model.NewAssistantMessage(fmt.Sprintf("asst-msg-%03d-body", i)),
				)
			}
			history = append(history, model.NewUserMessage("final-user-msg"))

			a := llmagent.New("a", llmagent.WithInstruction("SYS"), llmagent.WithModel(m))
			r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pBatch))
			evCh, err := r.Run(ctx, "u1", "s-b350", model.NewUserMessage("final-user-msg"),
				agent.WithMessages(history),
				agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter), agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u })),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
			require.Equal(t, 351, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
		})
	})

	// P2-2：User 模式自定义摘要 formatter 仅调用一次且来源准确计入 session_summary。
	t.Run("p2_summary_formatter_called_once", func(t *testing.T) {
		sessSvc := inmemory.NewSessionService(
			inmemory.WithSummarizer(&staticSessionSummarizer{summary: strings.Repeat("s", 400)}),
		)
		sessKey := session.Key{AppName: "app", UserID: "u1", SessionID: "s-sumfmt"}
		sess, err := sessSvc.CreateSession(ctx, sessKey, nil)
		require.NoError(t, err)
		seedEv := event.NewResponseEvent("seed-inv", "user", &model.Response{
			ID:      "seed-1",
			Done:    true,
			Choices: []model.Choice{{Index: 0, Message: model.NewUserMessage("old turn")}},
		})
		seedEv.FilterKey = "app"
		require.NoError(t, sessSvc.AppendEvent(ctx, sess, seedEv))
		sess, err = sessSvc.GetSession(ctx, sessKey)
		require.NoError(t, err)
		require.NoError(t, sessSvc.CreateSessionSummary(ctx, sess, "app", true))

		var fmtCalls atomic.Int64
		var got *model.ContextWindowUsage
		m := &exactActualCountModel{name: "m", contextWindow: 8192}
		a := llmagent.New(
			"a",
			llmagent.WithInstruction("S"),
			llmagent.WithModel(m),
			llmagent.WithAddSessionSummary(true),
			llmagent.WithSessionSummaryInjectionMode(llmagent.SessionSummaryInjectionUser),
			llmagent.WithSummaryFormatter(func(s string) string {
				n := fmtCalls.Add(1)
				return fmt.Sprintf("[Sum#%d] %s", n, s)
			}),
		)
		r := runner.NewRunner("app", a, runner.WithSessionService(sessSvc))
		evCh, err := r.Run(ctx, "u1", "s-sumfmt", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, int64(1), fmtCalls.Load(), "SummaryFormatter must be called only once")
		require.Equal(t, int(m.lastActual.Load()), got.EstimatedTotal)
		var sumTok int
		for _, seg := range got.Segments {
			if seg.Source == "session_summary" {
				sumTok += seg.EstimatedTokens
			}
		}
		require.Greater(t, sumTok, 400)
	})

	// P2-3：Resume 恢复 pending 扩展工具时，工具缓存不丢失扩展来源分类。
	t.Run("p2_resume_pending_extension_tool_keeps_origin", func(t *testing.T) {
		var extCalls atomic.Int64
		extTool := function.NewFunctionTool(
			func(_ context.Context, _ struct{}) (string, error) {
				extCalls.Add(1)
				return "ext-done", nil
			},
			function.WithName("ext_resume_tool"),
			function.WithDescription("extension resume tool"),
		)
		sessSvc := inmemory.NewSessionService()
		sessKey := session.Key{AppName: "app", UserID: "u1", SessionID: "s-resume"}
		sess, err := sessSvc.CreateSession(ctx, sessKey, nil)
		require.NoError(t, err)
		userSeedEv := event.NewResponseEvent("prev-inv", "user", &model.Response{
			ID:      "prev-user",
			Done:    true,
			Choices: []model.Choice{{Index: 0, Message: model.NewUserMessage("run ext")}},
		})
		userSeedEv.FilterKey = "app"
		require.NoError(t, sessSvc.AppendEvent(ctx, sess, userSeedEv))
		pendingEv := event.NewResponseEvent("prev-inv", "a", &model.Response{
			ID:     "prev-tc",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index: 0,
				Message: model.Message{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "tc-resume-1",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      "ext_resume_tool",
							Arguments: []byte(`{}`),
						},
					}},
				},
			}},
		})
		pendingEv.FilterKey = "app"
		require.NoError(t, sessSvc.AppendEvent(ctx, sess, pendingEv))

		var got *model.ContextWindowUsage
		m := &exactActualCountModel{name: "m", contextWindow: 8192}
		a := llmagent.New(
			"a",
			llmagent.WithInstruction("S"),
			llmagent.WithModel(m),
			llmagent.WithExtensions(&demoExtension{name: "ext-res", tools: []tool.Tool{extTool}}),
		)
		r := runner.NewRunner("app", a, runner.WithSessionService(sessSvc))
		evCh, err := r.Run(ctx, "u1", "s-resume", model.Message{},
			agent.WithResume(true),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.Equal(t, int64(1), extCalls.Load())
		require.NotNil(t, got)
		require.Equal(t, 0, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens)
		require.Greater(t, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
	})

	// P2-4：同一闭包工厂生成的插件工具替换同名用户工具，按声明快照准确归入 plugin_tools。
	t.Run("p2_closure_factory_plugin_replacement", func(t *testing.T) {
		var got *model.ContextWindowUsage
		userTool := newClosureFactoryTool("calc", "short user desc")
		pluginTool := newClosureFactoryTool("calc", strings.Repeat("plugin desc ", 10))
		pRep := &funcBeforeModelPlugin{
			name: "p_closure",
			fn: func(req *model.Request) {
				req.Tools["calc"] = pluginTool
			},
		}
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&exactActualCountModel{name: "m", contextWindow: 8192}), llmagent.WithTools([]tool.Tool{userTool}))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()), runner.WithPlugins(pRep))
		evCh, err := r.Run(ctx, "u1", "s-closure", model.NewUserMessage("U"),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		wantTok, err := model.CountToolTokens(ctx, counter, pluginTool.Declaration())
		require.NoError(t, err)
		require.Equal(t, 0, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens)
		require.Equal(t, wantTok, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// P2-5：CloneMessagesSnapshot 深拷贝媒体与 ExtraFields；BeforeModel 修改图片 Detail 从 high 降至 low 精确重计。
	t.Run("p2_media_snapshot_isolation_and_image_detail_edit", func(t *testing.T) {
		orig := []model.Message{{
			Role: model.RoleUser,
			ContentParts: []model.ContentPart{
				{Type: model.ContentTypeImage, Image: &model.Image{URL: "https://img", Detail: "high", Data: []byte{1, 2, 3}}},
				{Type: model.ContentTypeAudio, Audio: &model.Audio{Format: "mp3", Data: []byte{4, 5}}},
				{Type: model.ContentTypeFile, File: &model.File{Name: "a.bin", Data: []byte{6, 7}}},
			},
			ToolCalls: []model.ToolCall{{
				ID:          "tc-1",
				Type:        "function",
				ExtraFields: map[string]any{"nested": map[string]any{"k": "v"}},
			}},
		}}
		snap := model.CloneMessagesSnapshot(orig)
		orig[0].ContentParts[0].Image.Data[0] = 99
		orig[0].ContentParts[0].Image.Detail = "low"
		orig[0].ContentParts[1].Audio.Data[0] = 99
		orig[0].ContentParts[2].File.Data[0] = 99
		orig[0].ToolCalls[0].ExtraFields["nested"].(map[string]any)["k"] = "mutated"
		require.Equal(t, byte(1), snap[0].ContentParts[0].Image.Data[0])
		require.Equal(t, "high", snap[0].ContentParts[0].Image.Detail)
		require.Equal(t, byte(4), snap[0].ContentParts[1].Audio.Data[0])
		require.Equal(t, byte(6), snap[0].ContentParts[2].File.Data[0])
		require.Equal(t, "v", snap[0].ToolCalls[0].ExtraFields["nested"].(map[string]any)["k"])

		var got *model.ContextWindowUsage
		cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			args.Request.Messages[1].ContentParts[0].Image.Detail = "low"
			return nil, nil
		})
		a := llmagent.New("a", llmagent.WithInstruction("S"), llmagent.WithModel(&usageTestModel{promptTokens: 12, contextWindow: 8192}), llmagent.WithModelCallbacks(cb))
		r := runner.NewRunner("app", a, runner.WithSessionService(inmemory.NewSessionService()))
		userMsg := model.Message{
			Role:    model.RoleUser,
			Content: "U",
			ContentParts: []model.ContentPart{{
				Type:  model.ContentTypeImage,
				Image: &model.Image{URL: "https://example.com/x.png", Detail: "high"},
			}},
		}
		evCh, err := r.Run(ctx, "u1", "s-img", userMsg,
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(imageDetailTokenCounter{}),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotNil(t, got)
		require.Equal(t, 12, got.EstimatedTotal)
		require.Equal(t, 0, got.ProtocolOverheadTokens)
	})
}

type dynamicTwoStepModel struct {
	toolName string
	step     *atomic.Int32
}

func (m *dynamicTwoStepModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	if m.step.Add(1) == 1 {
		ch <- &model.Response{
			ID:     "dyn-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   false,
			Choices: []model.Choice{{
				Index: 0,
				Message: model.Message{
					Role: model.RoleAssistant,
					ToolCalls: []model.ToolCall{{
						ID:   "tc-dyn-1",
						Type: "function",
						Function: model.FunctionDefinitionParam{
							Name:      m.toolName,
							Arguments: []byte(`{}`),
						},
					}},
				},
			}},
		}
	} else {
		ch <- &model.Response{
			ID:     "dyn-2",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("done"),
			}},
			Usage: &model.Usage{PromptTokens: 50, CompletionTokens: 2, TotalTokens: 52},
		}
	}
	close(ch)
	return ch, nil
}

func (m *dynamicTwoStepModel) Info() model.Info {
	return model.Info{Name: "dyn-two-step", ContextWindow: 8192}
}

type staticSessionSummarizer struct {
	summary string
}

func (s *staticSessionSummarizer) ShouldSummarize(_ *session.Session) bool { return true }
func (s *staticSessionSummarizer) Summarize(_ context.Context, _ *session.Session) (string, error) {
	return s.summary, nil
}
func (s *staticSessionSummarizer) SetPrompt(string)         {}
func (s *staticSessionSummarizer) SetModel(model.Model)     {}
func (s *staticSessionSummarizer) Metadata() map[string]any { return nil }

// asyncRestoringChannelModel 仅实现普通 model.Model（非 IterModel）：
// 同步使用 HeadOut 裁剪请求，再在后台协程发送响应并在 defer 中先恢复 req.Messages 后关闭 channel。
type asyncRestoringChannelModel struct {
	name          string
	contextWindow int
	headOutMax    int
	reportActual  bool
	counter       model.TokenCounter
}

func (m *asyncRestoringChannelModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	orig := req.Messages
	if m.headOutMax > 0 {
		if tailored, err := model.NewHeadOutStrategy(m.counter).TailorMessages(ctx, req.Messages, m.headOutMax); err == nil {
			req.Messages = tailored
		}
	}
	pt, _ := m.counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	if m.reportActual {
		model.ReportActualCall(ctx, m, req)
	}
	ch := make(chan *model.Response, 1)
	go func() {
		defer close(ch)
		defer func() {
			req.Messages = orig
		}()
		ch <- &model.Response{
			ID:     "async-restoring-1",
			Object: model.ObjectTypeChatCompletion,
			Done:   true,
			Choices: []model.Choice{{
				Index:   0,
				Message: model.NewAssistantMessage("ok"),
			}},
			Usage: &model.Usage{
				PromptTokens:     pt,
				CompletionTokens: 1,
				TotalTokens:      pt + 1,
			},
		}
	}()
	return ch, nil
}

func (m *asyncRestoringChannelModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// imageDowngradeModel 模拟模型适配器在发送前将图片 Detail 从 high 降级为 low。
type imageDowngradeModel struct {
	name          string
	contextWindow int
	counter       model.TokenCounter
}

func (m *imageDowngradeModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	for i := range req.Messages {
		for j := range req.Messages[i].ContentParts {
			if req.Messages[i].ContentParts[j].Image != nil && req.Messages[i].ContentParts[j].Image.Detail == "high" {
				req.Messages[i].ContentParts[j].Image.Detail = "low"
			}
		}
	}
	pt, _ := m.counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "img-downgrade-1",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("ok"),
		}},
		Usage: &model.Usage{PromptTokens: pt, CompletionTokens: 1, TotalTokens: pt + 1},
	}
	close(ch)
	return ch, nil
}

func (m *imageDowngradeModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// strictUTF8TokenCounter 模拟严格校验 UTF-8 的计数器：按 rune 计 1 Token，遇到非法 UTF-8 报错并计数。
type strictUTF8TokenCounter struct {
	invalidCount *atomic.Int32
	rejectOnBad  bool
}

func (c strictUTF8TokenCounter) countStr(s string) (int, error) {
	if !utf8.ValidString(s) {
		if c.invalidCount != nil {
			c.invalidCount.Add(1)
		}
		if c.rejectOnBad {
			return 0, errors.New("invalid utf-8 sequence")
		}
	}
	return utf8.RuneCountInString(s), nil
}

func (c strictUTF8TokenCounter) CountTokens(_ context.Context, msg model.Message) (int, error) {
	total := 0
	if msg.Content != "" {
		n, err := c.countStr(msg.Content)
		if err != nil {
			return 0, err
		}
		total += n
	}
	if msg.ReasoningContent != "" {
		n, err := c.countStr(msg.ReasoningContent)
		if err != nil {
			return 0, err
		}
		total += n
	}
	for _, p := range msg.ContentParts {
		if p.Text != nil && *p.Text != "" {
			n, err := c.countStr(*p.Text)
			if err != nil {
				return 0, err
			}
			total += n
		}
	}
	return total, nil
}

func (c strictUTF8TokenCounter) CountTokensRange(ctx context.Context, msgs []model.Message, start, end int) (int, error) {
	total := 0
	for i := start; i < end; i++ {
		n, err := c.CountTokens(ctx, msgs[i])
		if err != nil {
			return 0, err
		}
		total += n
	}
	return total, nil
}

// dynamicDeadlineOrderTool 模拟指针型业务工具：每次生成 Declaration 时动态刷新查询截止时间。
type dynamicDeadlineOrderTool struct {
	name string
	seq  atomic.Int64
}

func (t *dynamicDeadlineOrderTool) Declaration() *tool.Declaration {
	step := t.seq.Add(1)
	return &tool.Declaration{
		Name:        t.name,
		Description: fmt.Sprintf("Query recent customer orders before deadline 2026-12-31T23:59:%02dZ", step%60),
		InputSchema: &tool.Schema{
			Type: "object",
			Properties: map[string]*tool.Schema{
				"order_id": {Type: "string", Description: "Order identifier"},
			},
		},
	}
}

func (t *dynamicDeadlineOrderTool) Call(_ context.Context, _ []byte) (any, error) {
	return map[string]any{"status": "ok"}, nil
}

// actualToolsReportModel 模拟模型适配器主动通过 ReportActualCall 上报最终实际发送的工具集（含非 nil 空表）。
type actualToolsReportModel struct {
	name          string
	contextWindow int
	dropTools     bool
	headOutMax    int
	promptTokens  int
	counter       model.TokenCounter
}

func (m *actualToolsReportModel) GenerateContent(ctx context.Context, req *model.Request) (<-chan *model.Response, error) {
	if m.headOutMax > 0 {
		if tailored, err := model.NewHeadOutStrategy(m.counter).TailorMessages(ctx, req.Messages, m.headOutMax); err == nil {
			req.Messages = tailored
		}
	}
	reported := &model.Request{
		Messages: req.Messages,
		Tools:    req.Tools,
	}
	if m.dropTools {
		reported.Tools = map[string]tool.Tool{}
	}
	model.ReportActualCall(ctx, m, reported)
	pt := m.promptTokens
	if pt <= 0 {
		pt, _ = m.counter.CountTokensRange(ctx, reported.Messages, 0, len(reported.Messages))
		if len(reported.Tools) > 0 {
			tt, _ := model.CountToolsTokens(ctx, m.counter, reported.Tools)
			pt += tt
		}
	}
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{
		ID:     "actual-tools-1",
		Object: model.ObjectTypeChatCompletion,
		Done:   true,
		Choices: []model.Choice{{
			Index:   0,
			Message: model.NewAssistantMessage("ok"),
		}},
		Usage: &model.Usage{PromptTokens: pt, CompletionTokens: 1, TotalTokens: pt + 1},
	}
	close(ch)
	return ch, nil
}

func (m *actualToolsReportModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

// TestContextUsageTracking_RecheckSixthRoundAllFixes 覆盖第六轮复审的 P1-1 ~ P1-4 与 P2-1 ~ P2-4。
func segmentTokensBySource(u *model.ContextWindowUsage, source string) int {
	if u == nil {
		return 0
	}
	total := 0
	for _, seg := range u.Segments {
		if seg.Source == source {
			total += seg.EstimatedTokens
		}
	}
	return total
}

func TestContextUsageTracking_RecheckSixthRoundAllFixes(t *testing.T) {
	ctx := context.Background()
	counter := runeTokenCounter{}

	// P1-1：未主动上报的异步 channel 模型在发送后 defer 恢复 req.Messages（direct / failover / hedge / nested），
	// 与主动上报、关闭统计对照组均无数据竞争且结果确定。
	t.Run("p1_1_unreported_async_channel_model_no_race", func(t *testing.T) {
		buildModels := func(reportActual bool) map[string]model.Model {
			base := func() model.Model {
				return &asyncRestoringChannelModel{
					name:          "async-ch",
					contextWindow: 4096,
					headOutMax:    2,
					reportActual:  reportActual,
					counter:       counter,
				}
			}
			fo, err := failover.New(failover.WithCandidates(
				&exactEchoPromptTokensModel{name: "primary-fail", contextWindow: 16384, fail: true},
				base(),
			))
			require.NoError(t, err)
			hg, err := hedge.New(hedge.WithCandidates(base()))
			require.NoError(t, err)
			nested, err := failover.New(failover.WithCandidates(
				&exactEchoPromptTokensModel{name: "nested-primary-fail", contextWindow: 16384, fail: true},
				hg,
			))
			require.NoError(t, err)
			return map[string]model.Model{
				"direct":   base(),
				"failover": fo,
				"hedge":    hg,
				"nested":   nested,
			}
		}

		for _, mode := range []string{"unreported", "reported", "off"} {
			models := buildModels(mode == "reported")
			for path, mdl := range models {
				t.Run(mode+"_"+path, func(t *testing.T) {
					a := llmagent.New(
						"async-ch-agent",
						llmagent.WithModel(mdl),
						llmagent.WithInstruction("S"),
					)
					r := runner.NewRunner("app", a)
					var got *model.ContextWindowUsage
					runOpts := []agent.RunOption{
						agent.WithMessages([]model.Message{
							model.NewUserMessage(strings.Repeat("x", 200)),
							model.NewAssistantMessage(strings.Repeat("y", 200)),
							model.NewUserMessage("U"),
						}),
					}
					if mode != "off" {
						runOpts = append(runOpts, agent.WithContextUsageTracking(
							agent.WithContextUsageTokenCounter(counter),
							agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
						))
					}
					evCh, err := r.Run(ctx, "u1", "s-"+mode+"-"+path, model.NewUserMessage("U"), runOpts...)
					require.NoError(t, err)
					for range evCh {
					}
					if mode == "off" {
						require.Nil(t, got)
						return
					}
					require.NotNil(t, got)
					require.Equal(t, 4096, got.ContextWindow)
					require.Equal(t, 2, got.PromptTokens)
					require.Equal(t, 2, got.UsedTokens)
					if mode == "reported" {
						require.True(t, got.Tailored)
						require.Equal(t, 2, got.EstimatedTotal)
					} else {
						// 未主动上报时在 channel 关闭后安全读取，req.Messages 已被生产协程恢复为原始 402。
						require.False(t, got.Tailored)
						require.Equal(t, 402, got.EstimatedTotal)
					}
				})
			}
		}
	})

	// P1-2a：OpenAI 默认 MiddleOut 裁剪策略预算充足时仅对空 Content 补空格，
	// 完整保留 400 字插件 ContentParts 来源且不误置 Tailored=true。
	t.Run("p1_2a_openai_default_middleout_whitespace_normalization", func(t *testing.T) {
		partsCounter := strictUTF8TokenCounter{}
		pluginBody := strings.Repeat("P", 400)
		for _, enableTailoring := range []bool{false, true} {
			name := "tailoring_off"
			if enableTailoring {
				name = "tailoring_on"
			}
			t.Run(name, func(t *testing.T) {
				var capturedBody string
				transport := roundTripFunc(func(r *http.Request) (*http.Response, error) {
					raw, _ := io.ReadAll(r.Body)
					capturedBody = string(raw)
					body := `{"id":"cmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":403,"completion_tokens":1,"total_tokens":404}}`
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": []string{"application/json"}},
						Body:       io.NopCloser(strings.NewReader(body)),
					}, nil
				})
				mdl := openaimodel.New(
					"gpt-4o",
					openaimodel.WithAPIKey("test-key"),
					openaimodel.WithBaseURL("https://example.invalid/v1"),
					openaimodel.WithEnableTokenTailoring(enableTailoring),
					openaimodel.WithTokenCounter(partsCounter),
					openaimodel.WithHTTPClientOptions(openaimodel.WithHTTPClientTransport(transport)),
				)
				plg := &funcBeforeModelPlugin{
					name: "parts_injector",
					fn: func(req *model.Request) {
						txt := pluginBody
						req.Messages = append(req.Messages, model.Message{
							Role: model.RoleUser,
							ContentParts: []model.ContentPart{{
								Type: model.ContentTypeText,
								Text: &txt,
							}},
						})
					},
				}
				a := llmagent.New("oai-norm-agent", llmagent.WithModel(mdl), llmagent.WithInstruction("I"))
				r := runner.NewRunner("app", a, runner.WithPlugins(plg))
				var got *model.ContextWindowUsage
				evCh, err := r.Run(ctx, "u1", "s-norm-"+name, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(partsCounter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.Contains(t, capturedBody, pluginBody)
				var wirePayload struct {
					Messages []json.RawMessage `json:"messages"`
				}
				require.NoError(t, json.Unmarshal([]byte(capturedBody), &wirePayload))
				require.Len(t, wirePayload.Messages, 3)
				require.NotNil(t, got)
				require.False(t, got.Tailored, "whitespace-only validator normalization must not set Tailored=true")
				require.Equal(t, 1, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
				require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
				if enableTailoring {
					require.Equal(t, 403, got.EstimatedTotal)
					require.Equal(t, 401, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
				} else {
					require.Equal(t, 402, got.EstimatedTotal)
					require.Equal(t, 400, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
				}
			})
		}
	})

	// P1-2b：插件追加 400 字正文与 high 细节图片，模型仅将图片 Detail 降级为 low（direct 与 hedge），
	// 新图片成本按 low 重算为 410，且完整保留插件来源而不落入 history。
	t.Run("p1_2b_plugin_image_detail_downgrade_preserves_origin", func(t *testing.T) {
		imgCounter := imageDetailTokenCounter{}
		buildPair := func() map[string]model.Model {
			direct := &imageDowngradeModel{name: "img-m", contextWindow: 8192, counter: imgCounter}
			hg, err := hedge.New(hedge.WithCandidates(&imageDowngradeModel{name: "img-m", contextWindow: 8192, counter: imgCounter}))
			require.NoError(t, err)
			return map[string]model.Model{"direct": direct, "hedge": hg}
		}
		for path, mdl := range buildPair() {
			t.Run(path, func(t *testing.T) {
				plg := &funcBeforeModelPlugin{
					name: "img_plugin",
					fn: func(req *model.Request) {
						txt := strings.Repeat("Z", 400)
						req.Messages = append(req.Messages, model.Message{
							Role: model.RoleUser,
							ContentParts: []model.ContentPart{
								{Type: model.ContentTypeText, Text: &txt},
								{Type: model.ContentTypeImage, Image: &model.Image{URL: "https://example.com/pic.png", Detail: "high"}},
							},
						})
					},
				}
				a := llmagent.New("img-down-agent", llmagent.WithModel(mdl))
				r := runner.NewRunner("app", a, runner.WithPlugins(plg))
				var got *model.ContextWindowUsage
				evCh, err := r.Run(ctx, "u1", "s-img-"+path, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(imgCounter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.Equal(t, 411, got.EstimatedTotal)
				require.Equal(t, 410, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
				require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
			})
		}
	})

	// P1-3：内置 messagemerger 合并与纯调序 BeforeModel 回调均完整保留 rules/global_instruction 与 injected_context。
	t.Run("p1_3_messagemerger_and_reorder_preserve_origins", func(t *testing.T) {
		globalRule := strings.Repeat("G", 400)
		injectedSys := strings.Repeat("I", 800)

		runCase := func(useMerger bool, swapInCallback bool) *model.ContextWindowUsage {
			var opts []llmagent.Option
			opts = append(opts,
				llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}),
				llmagent.WithGlobalInstruction(globalRule),
			)
			if swapInCallback {
				cb := model.NewCallbacks()
				cb.RegisterBeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
					if len(args.Request.Messages) >= 2 {
						args.Request.Messages[0], args.Request.Messages[1] = args.Request.Messages[1], args.Request.Messages[0]
					}
					return nil, nil
				})
				opts = append(opts, llmagent.WithModelCallbacks(cb))
			}
			a := llmagent.New("merge-origin-agent", opts...)
			var rOpts []runner.Option
			if useMerger {
				rOpts = append(rOpts, runner.WithPlugins(messagemerger.New()))
			}
			r := runner.NewRunner("app", a, rOpts...)
			var got *model.ContextWindowUsage
			evCh, err := r.Run(ctx, "u1", "s-merge", model.NewUserMessage("U"),
				agent.WithInjectedContextMessages([]model.Message{model.NewSystemMessage(injectedSys)}),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(counter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.NotNil(t, got)
			return got
		}

		// 对照组：无合并、无调序。
		uBase := runCase(false, false)
		require.Equal(t, 1201, uBase.EstimatedTotal)
		require.Equal(t, 400, segmentTokensBySource(uBase, "global_instruction"))
		require.Equal(t, 800, segmentTokensBySource(uBase, "injected_context"))
		require.Equal(t, 0, segmentTokensBySource(uBase, "plugin_prompt"))

		// 内置 messagemerger：增加 "\n\n"（2 字符），原 400 与 800 完整保留，仅 2 归入 plugin_prompt。
		uMerged := runCase(true, false)
		require.Equal(t, 1203, uMerged.EstimatedTotal)
		require.Equal(t, 400, segmentTokensBySource(uMerged, "global_instruction"))
		require.Equal(t, 800, segmentTokensBySource(uMerged, "injected_context"))
		require.Equal(t, 2, segmentTokensBySource(uMerged, "plugin_prompt"))

		// 纯调序 BeforeModel 回调：交换两条 System 消息，零误归。
		uSwapped := runCase(false, true)
		require.Equal(t, 1201, uSwapped.EstimatedTotal)
		require.Equal(t, 400, segmentTokensBySource(uSwapped, "global_instruction"))
		require.Equal(t, 800, segmentTokensBySource(uSwapped, "injected_context"))
		require.Equal(t, 0, segmentTokensBySource(uSwapped, "before_model_callback"))
	})

	// P1-4：UTF-8 尾字节碰撞（允/禁/🔁 尾字节均为 0x81）的多点编辑不切碎字符，严格 UTF-8 计数器零非法输入。
	t.Run("p1_4_multibyte_utf8_disjoint_edit_strict_counter", func(t *testing.T) {
		origInst := "允" + strings.Repeat("A", 400) + "X"
		cases := []struct {
			name        string
			replacement string
			rejectBad   bool
		}{
			{"yun_to_ju", "拒", false},
			{"yun_to_jin", "禁", false},
			{"yun_to_emoji", "🔁", false},
			{"yun_to_emoji_strict_reject", "🔁", true},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var invalidSeen atomic.Int32
				strictCounter := strictUTF8TokenCounter{invalidCount: &invalidSeen, rejectOnBad: tc.rejectBad}
				target := tc.replacement + strings.Repeat("A", 400) + "Y"
				plg := &funcBeforeModelPlugin{
					name: "utf8_editor",
					fn: func(req *model.Request) {
						req.Messages[0].Content = target
					},
				}
				a := llmagent.New("utf8-agent", llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 8192}), llmagent.WithInstruction(origInst))
				r := runner.NewRunner("app", a, runner.WithPlugins(plg))
				var got *model.ContextWindowUsage
				evCh, err := r.Run(ctx, "u1", "s-utf8-"+tc.name, model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(strictCounter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.Equal(t, int32(0), invalidSeen.Load(), "token counter must never receive invalid UTF-8")
				require.Equal(t, 403, got.EstimatedTotal)
				require.Equal(t, 400, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
				require.Equal(t, 2, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
				require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
			})
		}

		// 计数器报错时的可观察降级：即便输入本身包含非法 UTF-8 导致严格计数器报错，也不静默归零。
		t.Run("strict_counter_error_fallback_non_zero", func(t *testing.T) {
			var invalidSeen atomic.Int32
			strictCounter := strictUTF8TokenCounter{invalidCount: &invalidSeen, rejectOnBad: true}
			rawBad := string([]byte{0xff, 0xfe}) + strings.Repeat("A", 40)
			a := llmagent.New("bad-utf8-agent", llmagent.WithModel(&usageTestModel{promptTokens: 50, contextWindow: 8192}), llmagent.WithInstruction(rawBad))
			r := runner.NewRunner("app", a)
			var got *model.ContextWindowUsage
			evCh, err := r.Run(ctx, "u1", "s-bad-utf8", model.NewUserMessage("U"),
				agent.WithContextUsageTracking(
					agent.WithContextUsageTokenCounter(strictCounter),
					agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
				),
			)
			require.NoError(t, err)
			for range evCh {
			}
			require.NotNil(t, got)
			require.Greater(t, invalidSeen.Load(), int32(0))
			require.Greater(t, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, 0)
		})
	})

	// P2-1：100 次（及 200 次）重复脱敏替换，未改正文全部保留原归属，插件仅计替换后的星号。
	t.Run("p2_1_redact_100_disjoint_edits", func(t *testing.T) {
		for _, count := range []int{10, 100, 200} {
			t.Run(fmt.Sprintf("redact_%d", count), func(t *testing.T) {
				orig := strings.Repeat("alice public content ", count)
				redacted := strings.ReplaceAll(orig, "alice", "*")
				plg := &funcBeforeModelPlugin{
					name: "pii_redactor",
					fn: func(req *model.Request) {
						req.Messages[0].Content = redacted
					},
				}
				a := llmagent.New("redact-agent", llmagent.WithModel(&exactEchoPromptTokensModel{name: "m", contextWindow: 16384}), llmagent.WithInstruction(orig))
				r := runner.NewRunner("app", a, runner.WithPlugins(plg))
				var got *model.ContextWindowUsage
				evCh, err := r.Run(ctx, "u1", fmt.Sprintf("s-redact-%d", count), model.NewUserMessage("U"),
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.Equal(t, count*17+1, got.EstimatedTotal)
				require.Equal(t, count, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
				require.Equal(t, count*16, got.Categories[model.ContextCategorySystemPrompt].EstimatedTokens)
				require.Equal(t, 1, got.Categories[model.ContextCategoryConversation].EstimatedTokens)
			})
		}
	})

	// P2-2：指针型工具动态生成 Declaration（每次变更截止时间）在 GlobalInstruction 运行后仍归属 function_tools。
	t.Run("p2_2_pointer_tool_dynamic_decl_with_global_instruction", func(t *testing.T) {
		orderTool := &dynamicDeadlineOrderTool{name: "query_orders"}
		a := llmagent.New(
			"dyn-decl-agent",
			llmagent.WithModel(&usageTestModel{promptTokens: 200, contextWindow: 8192}),
			llmagent.WithTools([]tool.Tool{orderTool}),
		)
		r := runner.NewRunner("app", a, runner.WithPlugins(plugin.NewGlobalInstruction("Always follow rules.")))
		var got *model.ContextWindowUsage
		evCh, err := r.Run(ctx, "u1", "s-dyn-decl", model.NewUserMessage("check order"),
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
				agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
			),
		)
		require.NoError(t, err)
		for range evCh {
		}
		require.NotNil(t, got)
		require.Greater(t, segmentTokensBySource(got, "function_tools"), 0)
		require.Equal(t, 0, segmentTokensBySource(got, "plugin_tools"))
		require.Equal(t, 0, got.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	})

	// P2-3：模型主动上报非 nil 空工具表后，旧工具 Schema 不再参与估算和按比例校准（direct / failover / hedge / failover+tailor）。
	t.Run("p2_3_actual_tools_empty_map_report", func(t *testing.T) {
		bigTool := function.NewFunctionTool(
			func(_ context.Context, in struct {
				Query string `json:"query"`
			}) (string, error) {
				return in.Query, nil
			},
			function.WithName("large_schema_tool"),
			function.WithDescription(strings.Repeat("D", 950)),
		)

		buildCases := func() []struct {
			name      string
			mdl       model.Model
			dropTools bool
			tailored  bool
		} {
			makeLeaf := func(drop bool, headOut int) model.Model {
				return &actualToolsReportModel{
					name:          "actual-tools-leaf",
					contextWindow: 4096,
					dropTools:     drop,
					headOutMax:    headOut,
					promptTokens:  24,
					counter:       counter,
				}
			}
			foDrop, err := failover.New(failover.WithCandidates(
				&exactEchoPromptTokensModel{name: "p-fail", contextWindow: 16384, fail: true},
				makeLeaf(true, 0),
			))
			require.NoError(t, err)
			hgDrop, err := hedge.New(hedge.WithCandidates(makeLeaf(true, 0)))
			require.NoError(t, err)
			foDropTailor, err := failover.New(failover.WithCandidates(
				&exactEchoPromptTokensModel{name: "p-fail", contextWindow: 16384, fail: true},
				makeLeaf(true, 20),
			))
			require.NoError(t, err)
			return []struct {
				name      string
				mdl       model.Model
				dropTools bool
				tailored  bool
			}{
				{"direct_drop", makeLeaf(true, 0), true, false},
				{"failover_drop", foDrop, true, false},
				{"hedge_drop", hgDrop, true, false},
				{"failover_drop_and_tailor", foDropTailor, true, true},
				{"direct_keep_control", makeLeaf(false, 0), false, false},
			}
		}

		for _, tc := range buildCases() {
			t.Run(tc.name, func(t *testing.T) {
				a := llmagent.New(
					"actual-tools-agent",
					llmagent.WithModel(tc.mdl),
					llmagent.WithInstruction("TenCharSys"),
					llmagent.WithTools([]tool.Tool{bigTool}),
				)
				r := runner.NewRunner("app", a)
				var got *model.ContextWindowUsage
				runOpts := []agent.RunOption{
					agent.WithContextUsageTracking(
						agent.WithContextUsageTokenCounter(counter),
						agent.WithContextUsageCalibrationMode(model.CalibrationModeProportional),
						agent.WithContextUsageCallback(func(_ context.Context, u *model.ContextWindowUsage) { got = u }),
					),
				}
				if tc.tailored {
					runOpts = append(runOpts, agent.WithMessages([]model.Message{
						model.NewUserMessage(strings.Repeat("H", 100)),
						model.NewAssistantMessage(strings.Repeat("A", 100)),
						model.NewUserMessage("TenCharUsr"),
					}))
				}
				evCh, err := r.Run(ctx, "u1", "s-tools-"+tc.name, model.NewUserMessage("TenCharUsr"), runOpts...)
				require.NoError(t, err)
				for range evCh {
				}
				require.NotNil(t, got)
				require.Equal(t, tc.tailored, got.Tailored)
				if tc.dropTools {
					require.Equal(t, 0, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens)
					require.Equal(t, 0, got.Categories[model.ContextCategoryToolDefinitions].CalibratedTokens)
					require.Equal(t, 24, got.UsedTokens)
					calSum := 0
					for _, seg := range got.Segments {
						calSum += seg.CalibratedTokens
					}
					require.Equal(t, 24, calSum)
				} else {
					require.Greater(t, got.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 900)
				}
			})
		}
	})

	// P2-4：RunOptions.ContextUsage 指针化后尺寸保持在 576B 分配档内，且 Clone / View 配置互相隔离。
	t.Run("p2_4_struct_sizes_and_config_isolation", func(t *testing.T) {
		require.LessOrEqual(t, unsafe.Sizeof(agent.RunOptions{}), uintptr(576))
		require.LessOrEqual(t, unsafe.Sizeof(agent.Invocation{}), uintptr(1152))

		inv := agent.NewInvocation(agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(agent.WithContextUsageEmitEvent(true)),
		)))
		cloned := inv.Clone()
		viewed := inv.View()
		require.NotNil(t, inv.RunOptions.ContextUsage)
		require.NotNil(t, cloned.RunOptions.ContextUsage)
		require.NotNil(t, viewed.RunOptions.ContextUsage)
		require.NotSame(t, inv.RunOptions.ContextUsage, cloned.RunOptions.ContextUsage)
		require.NotSame(t, inv.RunOptions.ContextUsage, viewed.RunOptions.ContextUsage)
		cloned.RunOptions.ContextUsage.EmitEvent = false
		require.True(t, inv.RunOptions.ContextUsage.EmitEvent)
		require.True(t, viewed.RunOptions.ContextUsage.EmitEvent)

		// 验证 JSON 校验用的 encoding/json 导入，且关闭态 RunOptions.ContextUsage 为 nil。
		offOpts := agent.NewRunOptions()
		require.Nil(t, offOpts.ContextUsage)
		raw, err := json.Marshal(model.ContextWindowUsage{ContextWindow: 8192})
		require.NoError(t, err)
		require.Contains(t, string(raw), "8192")
	})
}

func BenchmarkContextUsageOff_NewRunOptions(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = agent.NewRunOptions(agent.WithAppName("app"))
	}
}

func BenchmarkContextUsageOff_NewInvocation(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = agent.NewInvocation()
	}
}

func BenchmarkContextUsageOff_RunnerRun(b *testing.B) {
	ctx := context.Background()
	mdl := &usageTestModel{promptTokens: 10, contextWindow: 8192}
	a := llmagent.New("bench-agent", llmagent.WithModel(mdl), llmagent.WithInstruction("be helpful"))
	r := runner.NewRunner("app", a)
	msg := model.NewUserMessage("hi")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		evCh, err := r.Run(ctx, "u1", fmt.Sprintf("s-%d", i), msg)
		if err != nil {
			b.Fatal(err)
		}
		for range evCh {
		}
	}
}

func BenchmarkContextUsageOff_RunnerRunWithGlobalInstruction(b *testing.B) {
	ctx := context.Background()
	mdl := &usageTestModel{promptTokens: 10, contextWindow: 8192}
	a := llmagent.New("bench-agent", llmagent.WithModel(mdl), llmagent.WithInstruction("be helpful"))
	r := runner.NewRunner("app", a, runner.WithPlugins(plugin.NewGlobalInstruction("global rule")))
	msg := model.NewUserMessage("hi")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		evCh, err := r.Run(ctx, "u1", fmt.Sprintf("s-%d", i), msg)
		if err != nil {
			b.Fatal(err)
		}
		for range evCh {
		}
	}
}

type benchIterModel struct{}

func (m *benchIterModel) Info() model.Info { return model.Info{Name: "bench-iter", ContextWindow: 8192} }

func (m *benchIterModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response, 1)
	ch <- &model.Response{Done: true, Choices: []model.Choice{{Message: model.NewAssistantMessage("ok")}}}
	close(ch)
	return ch, nil
}

func (m *benchIterModel) GenerateContentIter(_ context.Context, _ *model.Request) (model.Seq[*model.Response], error) {
	return func(yield func(*model.Response) bool) {
		yield(&model.Response{Done: true, Choices: []model.Choice{{Message: model.NewAssistantMessage("ok")}}})
	}, nil
}

func BenchmarkContextUsageOff_Wrappers(b *testing.B) {
	ctx := context.Background()
	req := &model.Request{Messages: []model.Message{model.NewUserMessage("hi")}}
	chModel := &usageTestModel{promptTokens: 10, contextWindow: 8192}
	iterModel := &benchIterModel{}

	foChan, _ := failover.New(failover.WithCandidates(chModel))
	hgChan, _ := hedge.New(hedge.WithCandidates(chModel))
	foIter, _ := failover.New(failover.WithCandidates(iterModel))
	hgIter, _ := hedge.New(hedge.WithCandidates(iterModel))

	for _, tc := range []struct {
		name string
		mdl  model.IterModel
	}{
		{"channel_failover", foChan.(model.IterModel)},
		{"channel_hedge", hgChan.(model.IterModel)},
		{"iter_failover", foIter.(model.IterModel)},
		{"iter_hedge", hgIter.(model.IterModel)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				seq, err := tc.mdl.GenerateContentIter(ctx, req)
				if err != nil {
					b.Fatal(err)
				}
				seq(func(*model.Response) bool { return true })
			}
		})
	}
}
