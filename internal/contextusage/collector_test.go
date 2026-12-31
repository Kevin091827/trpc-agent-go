//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package contextusage_test

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"trpc.group/trpc-go/trpc-agent-go/agent"
	"trpc.group/trpc-go/trpc-agent-go/internal/contextusage"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

type fakeModel struct {
	name          string
	contextWindow int
}

func (m *fakeModel) GenerateContent(_ context.Context, _ *model.Request) (<-chan *model.Response, error) {
	ch := make(chan *model.Response)
	close(ch)
	return ch, nil
}

func (m *fakeModel) Info() model.Info {
	return model.Info{Name: m.name, ContextWindow: m.contextWindow}
}

func TestCollector_CheckpointRestoreAndToolClassification(t *testing.T) {
	ctx := context.Background()
	inv := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(
				agent.WithContextUsageCalibrationMode(model.CalibrationModeProportional),
			),
		)),
	)
	collector := contextusage.Attach(inv, agent.ContextUsageConfigFromRunOptions(&inv.RunOptions), 1)
	require.NotNil(t, collector)
	defer contextusage.Detach(inv)

	collector.RecordText(model.ContextCategoryRules, "global_instruction", "", "Always be accurate.")
	collector.RecordText(model.ContextCategorySystemPrompt, "instruction", "", "You are a helpful assistant.")
	cp := collector.Checkpoint()

	// Record history then restore (simulating sync compaction rebuild).
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage(strings.Repeat("old history ", 100)),
	})
	collector.Restore(cp)
	collector.RecordText(model.ContextCategoryConversation, "session_summary", "system", "Compact summary.")
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage("Latest question?"),
	})

	// Record tool-result skill injection; should credit skills_mcp_plugin without double-deducting history.
	collector.RecordToolResultInjection(
		model.ContextCategorySkillsMCPPlugin,
		"skills_loaded",
		"pdf-reader",
		"call-1",
		"Full SKILL.md body content for pdf-reader.",
	)

	fnTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ A int }) (int, error) { return in.A, nil },
		function.WithName("calc"),
		function.WithDescription("Calculator"),
	)
	mcpTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Q string }) (string, error) { return in.Q, nil },
		function.WithName("mcp_query"),
		function.WithDescription("MCP query"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceMCP, Group: "github"}),
	)
	subAgentTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Target string }) (string, error) { return in.Target, nil },
		function.WithName("transfer_to_agent"),
		function.WithDescription("Transfer to sub-agent"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceSubAgent}),
	)

	req := &model.Request{
		Messages: []model.Message{
			model.NewSystemMessage("Always be accurate.\n\nYou are a helpful assistant.\n\nCompact summary."),
			model.NewUserMessage("Latest question?"),
		},
		Tools: map[string]tool.Tool{
			"calc":              fnTool,
			"mcp_query":         mcpTool,
			"transfer_to_agent": subAgentTool,
		},
	}

	before := collector.FinalizeBeforeModel(ctx, inv, &fakeModel{name: "test-model", contextWindow: 8192}, req)
	require.NotNil(t, before)
	require.Equal(t, model.ContextUsagePhaseBeforeModel, before.Phase)
	require.Equal(t, 8192, before.ContextWindow)
	require.Greater(t, before.Categories[model.ContextCategoryRules].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySystemPrompt].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategoryToolDefinitions].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategorySubAgentDefinitions].EstimatedTokens, 0)
	require.Greater(t, before.Categories[model.ContextCategoryConversation].EstimatedTokens, 0)

	// Simulate in-adapter EnableTokenTailoring dropping a message.
	req.Messages = []model.Message{
		req.Messages[0],
		model.NewUserMessage("Short"),
	}
	after := collector.FinalizeAfterModel(ctx, req, &model.Response{
		Done:  true,
		Usage: &model.Usage{PromptTokens: 500},
	})
	require.NotNil(t, after)
	require.Equal(t, model.ContextUsagePhaseAfterModel, after.Phase)
	require.True(t, after.Tailored)
	require.Equal(t, 500, after.PromptTokens)
	require.Equal(t, 500, after.UsedTokens)

	// Proportional calibration sum must strictly match PromptTokens.
	sum := 0
	for _, seg := range after.Segments {
		sum += seg.CalibratedTokens
	}
	require.Equal(t, 500, sum)
}

type recordingTokenCounter struct {
	recorded []string
}

func (r *recordingTokenCounter) CountTokens(_ context.Context, msg model.Message) (int, error) {
	if msg.Content != "" {
		r.recorded = append(r.recorded, msg.Content)
	}
	return len([]rune(msg.Content)), nil
}

func (r *recordingTokenCounter) CountTokensRange(ctx context.Context, msgs []model.Message, start, end int) (int, error) {
	total := 0
	for i := start; i < end; i++ {
		t, err := r.CountTokens(ctx, msgs[i])
		if err != nil {
			return 0, err
		}
		total += t
	}
	return total, nil
}

// R2 回归测试：插件在系统提示词末尾追加、头部前置、中间插入（含中英文混合）均能精确提取新增片段。
func TestCollector_RecordPluginDelta_ExactAppendPrependMiddleUTF8(t *testing.T) {
	ctx := context.Background()
	counter := &recordingTokenCounter{}
	inv := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(
				agent.WithContextUsageTokenCounter(counter),
			),
		)),
	)
	collector := contextusage.Attach(inv, agent.ContextUsageConfigFromRunOptions(&inv.RunOptions), 1)
	defer contextusage.Detach(inv)

	req := &model.Request{
		Messages: []model.Message{model.NewSystemMessage("original prompt")},
	}

	// 1. 末尾追加英文
	snap := contextusage.SnapshotRequest(req)
	req.Messages[0].Content += "\n\nXYZ"
	collector.RecordPluginDelta("p_append_en", model.ContextCategorySkillsMCPPlugin, "plugin_prompt", snap, req)

	// 2. 末尾追加中文（多字节 UTF-8）
	snap = contextusage.SnapshotRequest(req)
	req.Messages[0].Content += "\n\n中文安全规则"
	collector.RecordPluginDelta("p_append_zh", model.ContextCategoryRules, "plugin_prompt", snap, req)

	// 3. 头部前置
	snap = contextusage.SnapshotRequest(req)
	req.Messages[0].Content = "HEAD_RULE\n\n" + req.Messages[0].Content
	collector.RecordPluginDelta("p_prepend", model.ContextCategoryRules, "plugin_prompt", snap, req)

	// 4. 中间插入
	snap = contextusage.SnapshotRequest(req)
	req.Messages[0].Content = strings.Replace(req.Messages[0].Content, "original prompt", "original 中间插入 prompt", 1)
	collector.RecordPluginDelta("p_middle", model.ContextCategorySkillsMCPPlugin, "plugin_prompt", snap, req)

	usage := collector.FinalizeBeforeModel(ctx, inv, &fakeModel{name: "m", contextWindow: 8192}, req)
	require.NotNil(t, usage)
	require.Equal(t, []string{"HEAD_RULE\n\n", "original prompt", "中间插入 ", "\n\nXYZ", "\n\n中文安全规则"}, counter.recorded)
	require.Equal(t, len([]rune(req.Messages[0].Content)), usage.EstimatedTotal)
}

// R3 回归测试：未裁剪路径下，Skill 正文注入工具结果后不再对初始历史重复扣减。
func TestCollector_SkillToolResultInjection_NoDoubleDeduction(t *testing.T) {
	ctx := context.Background()
	counter := &recordingTokenCounter{} // 1 rune = 1 token，便于精确断言
	inv := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter)),
		)),
	)
	collector := contextusage.Attach(inv, agent.ContextUsageConfigFromRunOptions(&inv.RunOptions), 1)
	defer contextusage.Detach(inv)

	// 模拟 ContentRequestProcessor 记录未包含 Skill 正文的 200-rune 历史消息。
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage(strings.Repeat("a", 200)),
	})
	// 模拟 SkillsToolResultRequestProcessor 追加 12-rune Skill 正文。
	collector.RecordToolResultInjection(
		model.ContextCategorySkillsMCPPlugin,
		"skills_loaded",
		"demo-skill",
		"call-1",
		strings.Repeat("s", 12),
	)

	req := &model.Request{
		Messages: []model.Message{
			model.NewUserMessage(strings.Repeat("a", 200)),
			model.NewToolMessage("call-1", "skill_load", strings.Repeat("s", 12)),
		},
	}
	usage := collector.FinalizeBeforeModel(ctx, inv, &fakeModel{name: "m", contextWindow: 8192}, req)
	require.NotNil(t, usage)
	require.Equal(t, 200, usage.Categories[model.ContextCategoryConversation].EstimatedTokens)
	require.Equal(t, 12, usage.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	require.Equal(t, 212, usage.EstimatedTotal)
}

// R6 回归测试：
// 1. 等长内容替换能被 FNV-1a 指纹检测到（Tailored == true）；
// 2. 裁剪后用户模式摘要保留时只算一次（不与 history 重复），被裁掉时同步移除；
// 3. 裁剪后被裁掉的 Skill tool result 分段同步移除，留存的 Skill 保留且不重复计入 history。
func TestCollector_TailoringRecompute_EqualLengthAndDroppedSources(t *testing.T) {
	ctx := context.Background()
	counter := &recordingTokenCounter{} // 1 rune = 1 token
	inv := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter)),
		)),
	)
	collector := contextusage.Attach(inv, agent.ContextUsageConfigFromRunOptions(&inv.RunOptions), 1)
	defer contextusage.Detach(inv)

	userSummary := "[Summary] prev context"
	skill1Body := "[Skill1Body]"
	skill2Body := "[Skill2Body]"

	collector.RecordText(model.ContextCategorySystemPrompt, "instruction", "", "sys")
	collector.RecordText(model.ContextCategoryConversation, "session_summary", "user", userSummary)
	collector.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{
		model.NewUserMessage("u1"),
		model.NewToolMessage("tc-1", "skill_load", "ok1"),
		model.NewToolMessage("tc-2", "skill_load", "ok2"),
	})
	collector.RecordToolResultInjection(model.ContextCategorySkillsMCPPlugin, "skills_loaded", "skill-1", "tc-1", skill1Body)
	collector.RecordToolResultInjection(model.ContextCategorySkillsMCPPlugin, "skills_loaded", "skill-2", "tc-2", skill2Body)

	req := &model.Request{
		Messages: []model.Message{
			model.NewSystemMessage("sys"),
			model.NewUserMessage(userSummary + "\n\nu1"),
			model.NewToolMessage("tc-1", "skill_load", "ok1"+skill1Body),
			model.NewToolMessage("tc-2", "skill_load", "ok2"+skill2Body),
		},
	}
	before := collector.FinalizeBeforeModel(ctx, inv, &fakeModel{name: "m", contextWindow: 8192}, req)
	require.NotNil(t, before)

	// 场景 A：裁剪掉 tc-1（skill-1 所在轮次），保留 userSummary + tc-2（skill-2）。
	req.Messages = []model.Message{
		model.NewSystemMessage("sys"),
		model.NewUserMessage(userSummary + "\n\nu1"),
		model.NewToolMessage("tc-2", "skill_load", "ok2"+skill2Body),
	}
	after := collector.FinalizeAfterModel(ctx, req, &model.Response{Done: true})
	require.True(t, after.Tailored)

	// skill-1 应被移除，仅剩 skill-2。
	require.Equal(t, len([]rune(skill2Body)), after.Categories[model.ContextCategorySkillsMCPPlugin].EstimatedTokens)
	// 留存的 conversation 分段精确等于 userSummary+"\n\nu1" + ok2 = 29（与实际输入完全一致，不丢失分隔符）。
	expectedConv := len([]rune(userSummary+"\n\nu1")) + len([]rune("ok2"))
	require.Equal(t, expectedConv, after.Categories[model.ContextCategoryConversation].EstimatedTokens)

	// 场景 B：等长内容替换（消息数、字节数、首尾角色完全一致）仍能触发 Tailored=true。
	inv2 := agent.NewInvocation(
		agent.WithInvocationRunOptions(agent.NewRunOptions(
			agent.WithContextUsageTracking(agent.WithContextUsageTokenCounter(counter)),
		)),
	)
	c2 := contextusage.Attach(inv2, agent.ContextUsageConfigFromRunOptions(&inv2.RunOptions), 1)
	defer contextusage.Detach(inv2)
	c2.RecordMessages(model.ContextCategoryConversation, "history", "", []model.Message{model.NewUserMessage("abcd")})
	req2 := &model.Request{Messages: []model.Message{model.NewUserMessage("abcd")}}
	_ = c2.FinalizeBeforeModel(ctx, inv2, &fakeModel{name: "m", contextWindow: 8192}, req2)
	req2.Messages[0].Content = "wxyz" // 等长替换
	after2 := c2.FinalizeAfterModel(ctx, req2, &model.Response{Done: true})
	require.True(t, after2.Tailored)
}

// R5 基准测试：未开启统计时 FromInvocation 为无锁 0 分配快速路径。
func BenchmarkFromInvocation_Disabled(b *testing.B) {
	inv := agent.NewInvocation()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if c := contextusage.FromInvocation(inv); c != nil {
			b.Fatal("expected nil collector")
		}
	}
}
