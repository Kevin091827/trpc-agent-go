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
	// 未显式打标的 FunctionTool 返回零值，便于扩展/插件/外部来源优先归类，最终默认回退为 function_tools。
	require.Equal(t, tool.ToolMetadata{}, tool.MetadataOf(fnTool))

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

type streamOnlyStubTool struct {
	name string
}

func (s *streamOnlyStubTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: s.name, Description: "stream-only"}
}

func (s *streamOnlyStubTool) StreamableCall(_ context.Context, _ []byte) (*tool.StreamReader, error) {
	stream := tool.NewStream(1)
	stream.Writer.Send(tool.StreamChunk{Content: "stream-ok"}, nil)
	stream.Writer.Close()
	return stream.Reader, nil
}

type dualStubTool struct {
	name        string
	streamInner bool
}

func (d *dualStubTool) Declaration() *tool.Declaration {
	return &tool.Declaration{Name: d.name, Description: "dual"}
}

func (d *dualStubTool) Call(_ context.Context, _ []byte) (any, error) {
	return "sync-ok", nil
}

func (d *dualStubTool) StreamableCall(_ context.Context, _ []byte) (*tool.StreamReader, error) {
	stream := tool.NewStream(1)
	stream.Writer.Send(tool.StreamChunk{Content: "stream-ok"}, nil)
	stream.Writer.Close()
	return stream.Reader, nil
}

func (d *dualStubTool) StreamInner() bool { return d.streamInner }

// R1 回归测试：验证 tool.WithMetadata 严格保持与底层工具一致的接口能力与流式偏好。
func TestToolMetadata_PreservesInterfaceCapabilities(t *testing.T) {
	meta := tool.ToolMetadata{Source: tool.SourcePlugin, Group: "ext"}

	// 1. 仅同步工具：包装后满足 CallableTool，但不满足 StreamableTool。
	callableOnly := tool.WithMetadata(&stubTool{name: "sync_only"}, meta)
	_, okCallable := callableOnly.(tool.CallableTool)
	_, okStreamable := callableOnly.(tool.StreamableTool)
	require.True(t, okCallable)
	require.False(t, okStreamable)

	// 2. 仅流式工具：包装后满足 StreamableTool，但不满足 CallableTool。
	streamOnly := tool.WithMetadata(&streamOnlyStubTool{name: "stream_only"}, meta)
	_, okCallable = streamOnly.(tool.CallableTool)
	_, okStreamable = streamOnly.(tool.StreamableTool)
	require.False(t, okCallable)
	require.True(t, okStreamable)

	// 3. 双接口且关闭流式偏好：包装后保留双接口且 StreamInner() 返回 false。
	dualOff := tool.WithMetadata(&dualStubTool{name: "dual_off", streamInner: false}, meta)
	_, okCallable = dualOff.(tool.CallableTool)
	_, okStreamable = dualOff.(tool.StreamableTool)
	require.True(t, okCallable)
	require.True(t, okStreamable)
	pref, okPref := dualOff.(interface{ StreamInner() bool })
	require.True(t, okPref)
	require.False(t, pref.StreamInner())

	// G1 回归测试：NamedTool 外层再套 WithMetadata 时，StreamInner 必须忠实反映底层工具能力。
	namedSync := itool.NewNamedToolSet(&stubToolSet{
		name:  "ts",
		tools: []tool.Tool{&stubTool{name: "sync"}},
	}).Tools(context.Background())[0]
	wrappedNamedSync := tool.WithMetadata(namedSync, meta)
	pref, okPref = wrappedNamedSync.(interface{ StreamInner() bool })
	require.True(t, okPref)
	require.False(t, pref.StreamInner(), "WithMetadata(NamedTool(sync)) must report StreamInner()==false")

	namedStream := itool.NewNamedToolSet(&stubToolSet{
		name:  "ts",
		tools: []tool.Tool{&streamOnlyStubTool{name: "stream"}},
	}).Tools(context.Background())[0]
	wrappedNamedStream := tool.WithMetadata(namedStream, meta)
	pref, okPref = wrappedNamedStream.(interface{ StreamInner() bool })
	require.True(t, okPref)
	require.True(t, pref.StreamInner(), "WithMetadata(NamedTool(stream)) must report StreamInner()==true")

	namedDualOff := itool.NewNamedToolSet(&stubToolSet{
		name:  "ts",
		tools: []tool.Tool{&dualStubTool{name: "dual_off", streamInner: false}},
	}).Tools(context.Background())[0]
	wrappedNamedDualOff := tool.WithMetadata(namedDualOff, meta)
	pref, okPref = wrappedNamedDualOff.(interface{ StreamInner() bool })
	require.True(t, okPref)
	require.False(t, pref.StreamInner(), "WithMetadata(NamedTool(dual_off)) must preserve StreamInner()==false")
}
