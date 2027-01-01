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
	"strings"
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
	"trpc.group/trpc-go/trpc-agent-go/session/inmemory"
	"trpc.group/trpc-go/trpc-agent-go/skill"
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

func TestContextWindowUsageRebuiltConversation(t *testing.T) {
	svc := &summaryInjectingService{Service: inmemory.NewSessionService()}
	t.Cleanup(func() { require.NoError(t, svc.Close()) })
	sess := &session.Session{Summaries: map[string]*session.Summary{
		"": {Summary: strings.Repeat("old summary ", 100)},
	}}
	var got model.ContextWindowUsage
	opts := agent.NewRunOptions(agent.WithModelContextWindow(100),
		agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) { got = u },
			agent.WithContextUsageTokenCounter(model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1)))))
	inv := runInvocationWithUserMessage(&namedFlowModel{name: "rebuild"},
		agent.WithInvocationSession(sess), agent.WithInvocationSessionService(svc),
		agent.WithInvocationRunOptions(opts))
	var formatted []string
	f := New([]flow.RequestProcessor{
		processor.NewInstructionRequestProcessor("help", "rules"),
		processor.NewContentRequestProcessor(processor.WithAddSessionSummary(true),
			processor.WithSummaryFormatter(func(text string) string {
				formatted = append(formatted, text)
				return text
			})),
	}, nil, Options{EnableContextCompaction: true, ContextCompactionThresholdRatio: 0.8})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 16))
	require.NoError(t, err)
	require.Equal(t, 1, svc.Calls())
	require.Len(t, formatted, 2)
	require.Equal(t, "compressed history", formatted[1])
	require.Equal(t, []model.MessageUsage{
		{Category: model.MessageCategorySystem, Tokens: 8, WindowRatio: 0.08},
		{Category: model.MessageCategoryGlobalInstruction, Tokens: 5, WindowRatio: 0.05},
		{Category: model.MessageCategoryConversation, Tokens: 22, WindowRatio: 0.22},
	}, got.MessageBreakdown())
}

func TestContextWindowUsageCallbackEdits(t *testing.T) {
	var got model.ContextWindowUsage
	opts := agent.NewRunOptions(agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) { got = u },
		agent.WithContextUsageTokenCounter(model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1)))))
	inv := runInvocationWithUserMessage(&namedFlowModel{name: "edits"},
		agent.WithInvocationRunOptions(opts), agent.WithInvocationPlugins(plugin.MustNewManager(
			&hookPlugin{name: "replace-context", reg: func(r *plugin.Registry) {
				r.BeforeModel(func(context.Context, *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
					return &model.BeforeModelResult{Context: context.Background()}, nil
				})
			}}, plugin.NewGlobalInstruction("shared"))))
	cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, req *model.Request) (*model.Response, error) {
		*req.Messages[1].ContentParts[0].Text = "new"
		req.Messages = append(req.Messages, model.NewUserMessage("extra"))
		return nil, nil
	})
	part := "before"
	f := New([]flow.RequestProcessor{&seedMessagesRequestProcessor{messages: []model.Message{
		{Role: model.RoleUser, ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &part}}},
		model.NewUserMessage("kept"),
	}}}, nil, Options{ModelCallbacks: cb})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 8))
	require.NoError(t, err)
	require.Equal(t, []model.MessageUsage{
		{Category: model.MessageCategoryGlobalInstruction, Tokens: 6},
		{Category: model.MessageCategoryConversation, Tokens: 4},
		{Category: model.MessageCategoryOther, Tokens: 8},
	}, got.MessageBreakdown())
}

func TestContextWindowUsagePluginAndSkillMessages(t *testing.T) {
	var got model.ContextWindowUsage
	opts := agent.NewRunOptions(agent.WithModelContextWindow(1000),
		agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) { got = u },
			agent.WithContextUsageTokenCounter(model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1)))))
	mgr := plugin.MustNewManager(plugin.NewGlobalInstruction("rule"), &hookPlugin{name: "inject", reg: func(r *plugin.Registry) {
		r.BeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
			msgs := append([]model.Message{model.NewSystemMessage("start")}, args.Request.Messages...)
			text := "plugin text"
			args.Request.Messages = append(msgs, model.NewUserMessage("end"), model.Message{
				Role: model.RoleUser, ContentParts: []model.ContentPart{{Type: model.ContentTypeText, Text: &text}},
			})
			return &model.BeforeModelResult{Context: context.Background()}, nil
		})
	}})
	cb := model.NewCallbacks().RegisterBeforeModel(func(_ context.Context, req *model.Request) (*model.Response, error) {
		*req.Messages[len(req.Messages)-1].ContentParts[0].Text = "edit"
		req.Messages = append(req.Messages, model.NewUserMessage("extra"))
		return nil, nil
	})
	inv := runInvocationWithUserMessage(&namedFlowModel{name: "usage"}, agent.WithInvocationPlugins(mgr),
		agent.WithInvocationRunOptions(opts), agent.WithInvocationSession(&session.Session{}))
	inv.Session.SetState(skill.LoadedKey(inv.AgentName, "calc"), []byte("1"))
	repo := &testSkillRepo{skills: map[string]*skill.Skill{"calc": {Body: "math"}}}
	// Sanitizing the orphan call shifts the index of the materialized result.
	f := New([]flow.RequestProcessor{&seedMessagesRequestProcessor{messages: []model.Message{
		{Role: model.RoleAssistant, Content: "keep", ToolCalls: []model.ToolCall{
			{ID: "missing", Function: model.FunctionDefinitionParam{Name: "unused"}},
		}},
		model.NewUserMessage("ask"),
		model.NewToolMessage("id", "skill_load", "loaded: calc"),
	}}, processor.NewSkillsToolResultRequestProcessor(repo)}, nil, Options{ModelCallbacks: cb})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 8))
	require.NoError(t, err)
	require.NotNil(t, got.Estimate)
	row := func(category model.MessageCategory, tokens int) model.MessageUsage {
		return model.MessageUsage{Category: category, Tokens: tokens, WindowRatio: float64(tokens) / 1000}
	}
	skills := len("[Loaded] calc\n\nmath\nDocs loaded: none\n")
	require.Equal(t, []model.MessageUsage{
		row(model.MessageCategoryGlobalInstruction, 4),
		row(model.MessageCategorySkills, skills),
		row(model.MessageCategoryPlugin, 8),
		row(model.MessageCategoryConversation, got.Estimate.MessageTokens-4-skills-8-9),
		row(model.MessageCategoryOther, 9),
	}, got.MessageBreakdown())
}

func TestContextWindowUsagePluginFallbacks(t *testing.T) {
	for _, tt := range []struct {
		name   string
		inject func(*model.Request)
		other  int
	}{
		{"no edit", func(*model.Request) {}, 0},
		{"duplicate", func(req *model.Request) {
			req.Messages = append(req.Messages, model.NewUserMessage("ask"))
		}, 3},
		{"rewrite and insert", func(req *model.Request) {
			req.Messages[1].Content = "new"
			req.Messages = append(req.Messages, model.NewUserMessage("extra"))
		}, 8},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mgr := plugin.MustNewManager(plugin.NewGlobalInstruction("rule"), &hookPlugin{name: "custom", reg: func(r *plugin.Registry) {
				r.BeforeModel(func(_ context.Context, args *model.BeforeModelArgs) (*model.BeforeModelResult, error) {
					tt.inject(args.Request)
					return nil, nil
				})
			}})
			var got model.ContextWindowUsage
			opts := agent.NewRunOptions(agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) { got = u },
				agent.WithContextUsageTokenCounter(model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1)))))
			inv := runInvocationWithUserMessage(&namedFlowModel{name: "fallback"}, agent.WithInvocationPlugins(mgr),
				agent.WithInvocationRunOptions(opts), agent.WithInvocationSession(&session.Session{}))
			inv.Session.SetState(skill.LoadedKey(inv.AgentName, "calc"), []byte("1"))
			repo := &testSkillRepo{skills: map[string]*skill.Skill{"calc": {Body: "math"}}}
			// Without an overview the plugin prepends its rule to the skill fallback.
			f := New([]flow.RequestProcessor{
				&seedMessagesRequestProcessor{messages: []model.Message{model.NewUserMessage("ask")}},
				processor.NewSkillsToolResultRequestProcessor(repo),
			}, nil, Options{})
			_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 8))
			require.NoError(t, err)
			require.NotNil(t, got.Estimate)
			tokens := make(map[model.MessageCategory]int)
			for _, row := range got.MessageBreakdown() {
				tokens[row.Category] = row.Tokens
			}
			require.Equal(t, 4, tokens[model.MessageCategoryGlobalInstruction])
			require.Equal(t, 2, tokens[model.MessageCategorySystem])
			require.Positive(t, tokens[model.MessageCategorySkills])
			require.Zero(t, tokens[model.MessageCategoryPlugin])
			require.Equal(t, tt.other, tokens[model.MessageCategoryOther])
		})
	}
}

func TestContextWindowUsageNestedRun(t *testing.T) {
	var got model.ContextWindowUsage
	opts := agent.NewRunOptions(agent.WithContextWindowUsage(func(_ context.Context, u model.ContextWindowUsage) { got = u },
		agent.WithContextUsageTokenCounter(model.NewSimpleTokenCounter(model.WithApproxRunesPerToken(1)))))
	inv := runInvocationWithUserMessage(&namedFlowModel{name: "parent"},
		agent.WithInvocationRunOptions(opts), agent.WithInvocationPlugins(plugin.MustNewManager(plugin.NewGlobalInstruction("policy"))),
		agent.WithInvocationSession(&session.Session{Summaries: map[string]*session.Summary{"": {Summary: "past"}}}))
	cb := model.NewCallbacks().RegisterBeforeModel(func(ctx context.Context, req *model.Request) (*model.Response, error) {
		// A standalone estimate and an untracked child share the callback
		// context. Neither may consume or amend the parent's sources.
		estimate, err := model.EstimateRequestTokens(ctx, nil, req)
		require.NoError(t, err)
		require.Equal(t, []model.MessageUsage{{Category: model.MessageCategoryOther, Tokens: estimate.MessageTokens}},
			(model.ContextWindowUsage{Estimate: &estimate}).MessageBreakdown())
		child := runInvocationWithUserMessage(&namedFlowModel{name: "child"})
		f := New([]flow.RequestProcessor{processor.NewInstructionRequestProcessor("help", "child policy")}, nil, Options{})
		_, err = f.runOneStep(ctx, child, make(chan *event.Event, 8))
		return nil, err
	})
	// GlobalInstruction creates a new leading system message. The summary
	// remains in the second system message following the user seed.
	f := New([]flow.RequestProcessor{
		&seedMessagesRequestProcessor{messages: []model.Message{model.NewUserMessage("seed"), model.NewSystemMessage("help")}},
		processor.NewContentRequestProcessor(processor.WithAddSessionSummary(true),
			processor.WithSummaryFormatter(func(s string) string { return s })),
	}, nil, Options{ModelCallbacks: cb})
	_, err := f.runOneStep(context.Background(), inv, make(chan *event.Event, 16))
	require.NoError(t, err)
	require.Equal(t, []model.MessageUsage{
		{Category: model.MessageCategorySystem, Tokens: 6},
		{Category: model.MessageCategoryGlobalInstruction, Tokens: 6},
		{Category: model.MessageCategoryConversation, Tokens: 12},
	}, got.MessageBreakdown())
}
