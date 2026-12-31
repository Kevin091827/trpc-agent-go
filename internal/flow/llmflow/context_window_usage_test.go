//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package llmflow

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/event"
	"trpc.group/trpc-go/trpc-agent-go/internal/flow"
	"trpc.group/trpc-go/trpc-agent-go/internal/flow/processor"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/plugin"
	"trpc.group/trpc-go/trpc-agent-go/session"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

func TestContextWindowUsagePerModelCall(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	m := &twoStepToolCallModel{}
	fn := function.NewFunctionTool(func(context.Context, *struct{}) (*struct{}, error) {
		return &struct{}{}, nil
	}, function.WithName("intra_run_tool"))
	var snapshots []model.ContextWindowUsage
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		snapshots = append(snapshots, u)
	}, agent.WithContextUsageTokenCounter(counter))
	inv := runInvocationWithUserMessage(m,
		agent.WithInvocationAgent(&minimalAgent{tools: []tool.Tool{fn}}),
		agent.WithInvocationSession(&session.Session{}),
		agent.WithInvocationRunOptions(agent.NewRunOptions(observe, agent.WithModelContextWindow(4096))),
	)
	callbacks := model.NewCallbacks().RegisterBeforeModel(
		func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			// The first snapshot must be available by the next model call.
			if len(snapshots) == 1 {
				args.Request.Messages = append(args.Request.Messages, model.NewUserMessage("extra"))
			}
			return nil, nil
		})
	f := newRunFlow([]flow.ResponseProcessor{processor.NewFunctionCallResponseProcessor(false, nil)},
		Options{ModelCallbacks: callbacks})
	ch, err := f.Run(ctx, inv)
	require.NoError(t, err)
	for ev := range ch {
		if ev.RequiresCompletion {
			require.NoError(t, inv.NotifyCompletion(ctx, agent.GetAppendEventNoticeKey(ev.ID)))
		}
		require.Nil(t, ev.Error)
	}
	require.Equal(t, 2, m.Calls())
	require.Len(t, snapshots, 2)
	for i, u := range snapshots {
		require.Equal(t, inv.InvocationID, u.InvocationID)
		require.Equal(t, inv.AgentName, u.AgentName)
		require.Equal(t, i+1, u.CallIndex)
		require.Equal(t, m.Info().Name, u.ModelName)
		require.Equal(t, 4096, u.ContextWindow)
		require.Equal(t, model.ContextUsageSourceEstimated, u.Source)
		require.NotNil(t, u.Estimate)
		require.Equal(t, []int{4, 9}[i], u.Estimate.MessageTokens)
		require.Positive(t, u.Estimate.ToolDeclarationTokens)
		parts := u.ToolDeclarationBreakdown()
		require.Len(t, parts, 1)
		require.Equal(t, tool.KindFunction, parts[0].Kind)
		require.Equal(t, u.Estimate.ToolDeclarationTokens, parts[0].Tokens)
		require.Equal(t, u.Estimate.TotalTokens(), u.UsedTokens)
		_, ok := u.EstimationDelta()
		require.False(t, ok)
	}
}

type usageTool struct {
	name string
	kind tool.Kind
}

func (t usageTool) Declaration() *tool.Declaration { return &tool.Declaration{Name: t.name} }
func (t usageTool) ToolKind() tool.Kind            { return t.kind }

func TestContextWindowUsageFinalToolDeclarations(t *testing.T) {
	ctx := context.Background()
	kept := usageTool{"keep", tool.KindKnowledge}
	added := usageTool{"plugin_tool", tool.KindSkill}
	replaced := usageTool{"lookup", tool.KindMCP}
	tools := []tool.Tool{
		kept, usageTool{"lookup", tool.KindFunction},
		usageTool{"filtered", tool.KindSubAgent}, usageTool{"removed", tool.KindOther},
	}
	mgr := plugin.MustNewManager(&hookPlugin{name: "inject", reg: func(r *plugin.Registry) {
		r.BeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			args.Request.Tools[added.name] = added
			return nil, nil
		})
	}})
	callbacks := model.NewCallbacks().RegisterBeforeModel(
		func(_ context.Context, req *model.Request) (*model.Response, error) {
			delete(req.Tools, "removed")
			req.Tools[replaced.name] = replaced
			return nil, nil
		})
	var got model.ContextWindowUsage
	counter := model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1))
	opts := agent.NewRunOptions(
		agent.WithToolFilter(tool.NewExcludeToolNamesFilter("filtered")),
		agent.WithModelContextWindow(4096),
		agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
			got = u
		}, agent.WithContextUsageTokenCounter(counter)),
	)
	inv := runInvocationWithUserMessage(&namedFlowModel{name: "test"},
		agent.WithInvocationAgent(&minimalAgent{tools: tools}),
		agent.WithInvocationPlugins(mgr), agent.WithInvocationRunOptions(opts))
	f := newRunFlow(nil, Options{ModelCallbacks: callbacks})
	_, err := f.runOneStep(ctx, inv, make(chan *event.Event, 8))
	require.NoError(t, err)
	require.NotNil(t, got.Estimate)
	var want []model.ToolDeclarationUsage
	total := 0
	for _, item := range []usageTool{kept, added, replaced} {
		req := &model.Request{Tools: map[string]tool.Tool{item.name: item}}
		estimate, err := model.EstimateRequestTokens(ctx, counter, req)
		require.NoError(t, err)
		n := estimate.ToolDeclarationTokens
		total += n
		want = append(want, model.ToolDeclarationUsage{Kind: item.kind, Tokens: n, WindowRatio: float64(n) / 4096})
	}
	require.ElementsMatch(t, want, got.ToolDeclarationBreakdown())
	require.Equal(t, total, got.Estimate.ToolDeclarationTokens)
}

func TestContextWindowUsageStream(t *testing.T) {
	m := &mockIterModel{IterSeq: func(yield func(*model.Response) bool) {
		for _, frame := range []struct {
			partial bool
			prompt  int
		}{{true, 3}, {false, 20}, {false, 42}, {true, 5}} {
			if !yield(&model.Response{
				IsPartial: frame.partial,
				Usage:     &model.Usage{PromptTokens: frame.prompt},
				Choices:   []model.Choice{{Message: model.NewAssistantMessage("part")}},
			}) {
				return
			}
		}
		yield(&model.Response{Done: true, Choices: []model.Choice{{Message: model.NewAssistantMessage("done")}}})
	}}
	var snapshots []model.ContextWindowUsage
	var callbackInvocation *agent.Invocation
	observe := agent.WithContextWindowUsage(func(ctx context.Context, u model.ContextWindowUsage) {
		callbackInvocation, _ = agent.InvocationFromContext(ctx)
		snapshots = append(snapshots, u)
	})
	inv := runInvocationWithUserMessage(m, agent.WithInvocationAgent(&minimalAgent{}),
		agent.WithInvocationRunOptions(agent.NewRunOptions(observe, agent.WithModelContextWindow(100))))
	replacement := agent.NewInvocation()
	callbacks := model.NewCallbacks().RegisterBeforeModel(
		func(ctx context.Context, _ *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			return &model.BeforeModelResult{Context: agent.NewInvocationContext(ctx, replacement)}, nil
		})
	var modified bool
	callbacks.RegisterAfterModel(
		func(_ context.Context, args *model.AfterModelArgs) (*model.AfterModelResult, error) {
			if args.Response.Usage != nil && args.Response.Usage.PromptTokens == 42 {
				args.Response.Usage.PromptTokens = 0
				modified = true
			}
			return nil, nil
		})
	f := newRunFlow(nil, Options{ModelCallbacks: callbacks})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 8))
	require.NoError(t, err)
	require.True(t, modified)
	require.Len(t, snapshots, 1)
	u := snapshots[0]
	require.Same(t, replacement, callbackInvocation)
	require.Equal(t, inv.InvocationID, u.InvocationID)
	require.Equal(t, model.ContextUsageSourceReported, u.Source)
	require.Equal(t, 42, u.PromptTokens)
	require.Equal(t, 42, u.UsedTokens)
	require.InDelta(t, 0.42, u.UsageRatio(), 1e-9)
	delta, ok := u.EstimationDelta()
	require.True(t, ok)
	require.Equal(t, 41, delta)
}

func TestContextWindowUsageSkipsCustomResponse(t *testing.T) {
	called := false
	observe := agent.WithContextWindowUsage(func(context.Context, model.ContextWindowUsage) {
		called = true
	})
	inv := runInvocationWithUserMessage(&mockModel{ShouldError: true},
		agent.WithInvocationAgent(&minimalAgent{}),
		agent.WithInvocationRunOptions(agent.NewRunOptions(observe)))
	callbacks := model.NewCallbacks().RegisterBeforeModel(
		func(context.Context, *model.Request) (*model.Response, error) {
			return &model.Response{
				Done: true, Usage: &model.Usage{PromptTokens: 123},
				Choices: []model.Choice{{Message: model.NewAssistantMessage("cached")}},
			}, nil
		})
	f := newRunFlow(nil, Options{ModelCallbacks: callbacks})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 8))
	require.NoError(t, err)
	require.False(t, called)
}

func TestContextWindowUsageAccounting(t *testing.T) {
	for _, tc := range []struct {
		name            string
		mode            model.PromptCacheAccounting
		raw, read, want int
	}{
		{"inclusive", model.PromptCacheAccountingInclusive, 77, 20, 77},
		{"unspecified", model.PromptCacheAccountingUnspecified, 77, 20, 77},
		{"exclusive", model.PromptCacheAccountingExclusive, 52, 20, 77},
		{"cached alias", model.PromptCacheAccountingExclusive, 52, 0, 77},
		{"entirely cached", model.PromptCacheAccountingExclusive, 0, 20, 25},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := reportedInputTokens(&model.Usage{
				PromptTokens: tc.raw, CompletionTokens: 100, PromptCacheAccounting: tc.mode,
				PromptTokensDetails: model.PromptTokensDetails{
					CachedTokens: 20, CacheReadTokens: tc.read, CacheCreationTokens: 5,
				},
			})
			require.Equal(t, tc.want, got)
		})
	}
}

func TestContextWindowUsageFallback(t *testing.T) {
	ctx := context.Background()
	req := model.NewRequest([]model.Message{model.NewUserMessage("test")})
	var got []model.ContextWindowUsage
	observe := agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) {
		got = append(got, u)
	}, agent.WithContextUsageTokenCounter(fixedSummaryViewTokenCounter{err: errors.New("unavailable")}))
	inv := agent.NewInvocation(agent.WithInvocationRunOptions(agent.NewRunOptions(observe)))
	first := newContextUsageTracker(ctx, inv, req, &compactingModel{name: "gpt-4o", window: 8192})
	second := newContextUsageTracker(ctx, inv, req, &compactingModel{name: "gpt-4o"})
	child := newContextUsageTracker(ctx, inv.Clone(), req, &compactingModel{name: "unknown-private"})

	for _, tracker := range []*contextUsageTracker{first, second, child} {
		tracker.observe(ctx, func(yield func(*model.Response) bool) {
			if tracker != child {
				yield(&model.Response{IsPartial: true, Usage: &model.Usage{PromptTokens: 42}})
			}
			yield(&model.Response{Done: true, Usage: &model.Usage{TimingInfo: &model.TimingInfo{}}})
		})(func(*model.Response) bool { return true })
	}
	require.Len(t, got, 3)
	require.Nil(t, got[0].Estimate)
	require.Equal(t, model.ContextUsageSourceReported, got[0].Source)
	require.Equal(t, 42, got[0].UsedTokens)
	require.Equal(t, 8192, got[0].ContextWindow)
	window, ok := model.LookupModelContextWindow("gpt-4o")
	require.True(t, ok)
	require.Equal(t, window, got[1].ContextWindow)
	require.Equal(t, 2, got[1].CallIndex)
	require.Equal(t, 1, got[2].CallIndex)
	require.Zero(t, got[2].ContextWindow)
	require.Equal(t, model.ContextUsageSourceUnknown, got[2].Source)
	require.Zero(t, got[2].UsedTokens)

	// With tracking off, even the model's Info method must be left alone.
	require.Nil(t, newContextUsageTracker(ctx, agent.NewInvocation(), req, nil))
}

func TestContextWindowUsageStoppedStream(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	count := 0
	observe := agent.WithContextWindowUsage(func(context.Context, model.ContextWindowUsage) {
		count++
		panic("broken observer")
	})
	inv := agent.NewInvocation(agent.WithInvocationRunOptions(agent.NewRunOptions(observe)))
	run := func(response *model.Response, consume bool) {
		tracker := newContextUsageTracker(ctx, inv, model.NewRequest(nil), &mockModel{})
		tracker.observe(ctx, func(yield func(*model.Response) bool) {
			yield(response)
		})(func(*model.Response) bool { return consume })
	}
	run(&model.Response{Error: &model.ResponseError{Message: "failed"}}, true)
	run(&model.Response{IsPartial: true}, false)
	require.Zero(t, count)
	run(&model.Response{Done: true}, true)
	require.Equal(t, 1, count)
	cancel()
	run(&model.Response{IsPartial: true}, true)
	require.Equal(t, 1, count)
}
