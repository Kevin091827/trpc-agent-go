//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package tool_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	itool "trpc.group/trpc-go/trpc-agent-go/internal/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool"
	"trpc.group/trpc-go/trpc-agent-go/tool/function"
)

type stubTool struct {
	name string
}

func (s *stubTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: s.name, Description: "stub"}
}

func (s *stubTool) Call(_ context.Context, _ []byte) (any, error) {
	return "ok", nil
}

type stubToolSet struct {
	name  string
	tools []tool.Tool
}

func (s *stubToolSet) Tools(_ context.Context) []tool.Tool { return s.tools }
func (s *stubToolSet) Close() error                        { return nil }
func (s *stubToolSet) Name() string                        { return s.name }

func TestToolMetadata_WithMetadataAndUnwrap(t *testing.T) {
	base := &stubTool{name: "raw"}
	require.Equal(t, tool.ToolMetadata{}, tool.MetadataOf(base))

	wrapped := tool.WithMetadata(base, tool.ToolMetadata{
		Source: tool.SourceMCP,
		Group:  "github",
	})
	require.Equal(t, tool.ToolMetadata{
		Source: tool.SourceMCP,
		Group:  "github",
	}, tool.MetadataOf(wrapped))

	callable, ok := wrapped.(tool.CallableTool)
	require.True(t, ok)
	res, err := callable.Call(context.Background(), nil)
	require.NoError(t, err)
	require.Equal(t, "ok", res)

	// NamedToolSet wrapping preserves metadata and fills Group when empty.
	mcpNoGroup := tool.WithMetadata(base, tool.ToolMetadata{Source: tool.SourceMCP})
	ts := itool.NewNamedToolSet(&stubToolSet{
		name:  "my_mcp",
		tools: []tool.Tool{mcpNoGroup},
	})
	prefixed := ts.Tools(context.Background())
	require.Len(t, prefixed, 1)
	require.Equal(t, tool.ToolMetadata{
		Source: tool.SourceMCP,
		Group:  "my_mcp",
	}, tool.MetadataOf(prefixed[0]))
}

func TestFunctionToolMetadata(t *testing.T) {
	fnTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Q string }) (string, error) { return in.Q, nil },
		function.WithName("search"),
		function.WithDescription("search something"),
	)
	require.Equal(t, tool.ToolMetadata{Source: tool.SourceFunction}, tool.MetadataOf(fnTool))

	customTool := function.NewFunctionTool(
		func(_ context.Context, in struct{ Q string }) (string, error) { return in.Q, nil },
		function.WithName("kb_search"),
		function.WithDescription("search kb"),
		function.WithMetadata(tool.ToolMetadata{Source: tool.SourceKnowledge, Group: "docs"}),
	)
	require.Equal(t, tool.ToolMetadata{
		Source: tool.SourceKnowledge,
		Group:  "docs",
	}, tool.MetadataOf(customTool))
}
