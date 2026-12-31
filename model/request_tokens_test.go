//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package model

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"

	"trpc.group/trpc-go/trpc-agent-go/tool"
)

type estimateTool struct {
	decl  *tool.Declaration
	calls int
}

func (t *estimateTool) Declaration() *tool.Declaration {
	t.calls++
	return t.decl
}

func ExampleEstimateRequestTokens() {
	req := NewRequest([]Message{NewUserMessage("weather?")})
	req.Tools = map[string]tool.Tool{
		"weather": &estimateTool{decl: &tool.Declaration{
			Name: "weather", Description: "Forecast", InputSchema: &tool.Schema{Type: "object"},
		}},
	}
	estimate, err := EstimateRequestTokens(context.Background(), nil, req)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(estimate.MessageTokens, estimate.ToolDeclarationTokens, estimate.TotalTokens())
	// Output: 2 18 20
}

func TestEstimateRequestTokens(t *testing.T) {
	ctx := context.Background()
	counter := NewSimpleTokenCounter(WithApproxRunesPerToken(1))
	lookup := &estimateTool{decl: &tool.Declaration{
		Name: "lookup", Description: "查找城市",
		InputSchema: &tool.Schema{Type: "object", Properties: map[string]*tool.Schema{
			"city": {Type: "string", Enum: []any{"北京", "杭州"}},
		}},
		OutputSchema: &tool.Schema{Type: "number"},
	}}
	save := &estimateTool{decl: &tool.Declaration{Name: "save"}}
	req := &Request{
		Messages: []Message{
			NewUserMessage("weather"),
			{Role: RoleAssistant, ToolCalls: []ToolCall{{
				ID: "call-1", Function: FunctionDefinitionParam{Name: "lookup"},
			}}},
			NewToolMessage("call-1", "lookup", "20"),
		},
		Tools: map[string]tool.Tool{"save": save, "lookup": lookup},
	}

	got, err := EstimateRequestTokens(ctx, counter, req)
	require.NoError(t, err)
	messages, err := counter.CountTokensRange(ctx, req.Messages, 0, len(req.Messages))
	require.NoError(t, err)
	require.Equal(t, messages, got.MessageTokens)
	tools := 0
	for _, item := range []*estimateTool{lookup, save} {
		require.Equal(t, 1, item.calls)
		raw, err := json.Marshal(item.decl)
		require.NoError(t, err)
		tools += utf8.RuneCount(raw)
	}
	require.Equal(t, tools, got.ToolDeclarationTokens)
	require.Equal(t, messages+tools, got.TotalTokens())
}

func TestEstimateRequestTokensDefaults(t *testing.T) {
	ctx := context.Background()
	got, err := EstimateRequestTokens(ctx, nil, &Request{})
	require.NoError(t, err)
	require.Zero(t, got)

	req := NewRequest([]Message{NewUserMessage("abcdefgh")})
	got, err = EstimateRequestTokens(ctx, nil, req)
	require.NoError(t, err)
	require.Equal(t, RequestTokenEstimate{MessageTokens: 2}, got)

	req = &Request{Tools: map[string]tool.Tool{
		"missing": nil, "typed": (*estimateTool)(nil), "empty": &estimateTool{},
		"valid": &estimateTool{decl: &tool.Declaration{Name: "valid"}},
	}}
	got, err = EstimateRequestTokens(ctx, nil, req)
	require.NoError(t, err)
	require.Zero(t, got.MessageTokens)
	require.Positive(t, got.ToolDeclarationTokens)
}

func TestEstimateRequestTokensErrors(t *testing.T) {
	ctx := context.Background()
	_, err := EstimateRequestTokens(ctx, nil, nil)
	require.Error(t, err)

	req := NewRequest([]Message{NewUserMessage("hello")})
	got, err := EstimateRequestTokens(ctx, &mockErrorTokenCounter{}, req)
	require.ErrorContains(t, err, "mock error")
	require.Zero(t, got)

	decl := &tool.Declaration{Name: "broken", InputSchema: &tool.Schema{Default: make(chan int)}}
	req.Tools = map[string]tool.Tool{"broken": &estimateTool{decl: decl}}
	got, err = EstimateRequestTokens(ctx, nil, req)
	require.ErrorContains(t, err, "broken")
	require.ErrorAs(t, err, new(*json.UnsupportedTypeError))
	require.Zero(t, got)

	req.Messages = nil
	decl.InputSchema = nil
	got, err = EstimateRequestTokens(ctx, &mockErrorTokenCounter{}, req)
	require.ErrorContains(t, err, "broken")
	require.ErrorContains(t, err, "mock error")
	require.Zero(t, got)

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = EstimateRequestTokens(canceled, nil, req)
	require.ErrorIs(t, err, context.Canceled)
}
