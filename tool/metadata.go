//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package tool

import (
	"context"
)

// Source 标识工具的来源分类，用于可观测性与上下文窗口占用归因。
type Source string

const (
	// SourceFunction 普通函数工具（通过 WithTools / function.NewFunctionTool 注册）。
	SourceFunction Source = "function"
	// SourceMCP MCP 协议工具（来自 MCP Server 或 MCP Broker）。
	SourceMCP Source = "mcp"
	// SourceSkill 内置 Skill 工具（如 skill_load、skill_run、skill_exec 等）。
	SourceSkill Source = "skill"
	// SourceSubAgent 子智能体调用工具（如 transfer_to_agent、AgentTool）。
	SourceSubAgent Source = "subagent"
	// SourceKnowledge 内置知识库检索工具。
	SourceKnowledge Source = "knowledge"
	// SourcePlugin 插件或 Agent 扩展（Extension）贡献的工具。
	SourcePlugin Source = "plugin"
	// SourceWorkspace 执行器工作区工具（如 workspace_exec、workspace_save_artifact）。
	SourceWorkspace Source = "workspace"
	// SourceExternal 外部传入的工具（如 RunOptions.ExternalTools）。
	SourceExternal Source = "external"
)

// ToolMetadata 描述工具的可选来源与分组元数据。
type ToolMetadata struct {
	// Source 工具来源大类。
	Source Source
	// Group 可选子分组标识，如 MCP Server 名、ToolSet 名、Plugin 名或 Extension 名。
	Group string
}

// MetadataProvider 是工具可选实现的接口，用于在不修改核心 Tool 接口的前提下暴露来源元数据。
type MetadataProvider interface {
	ToolMetadata() ToolMetadata
}

type originalToolProvider interface {
	Original() Tool
}

// MetadataOf 读取工具 t 的来源元数据。
// 若 t 实现了 MetadataProvider 则直接返回；若 t 通过 Original() 包装了底层工具，则逐层解包查找；
// 若未附带任何元数据则返回零值。
func MetadataOf(t Tool) ToolMetadata {
	for cur := t; cur != nil; {
		if mp, ok := cur.(MetadataProvider); ok {
			meta := mp.ToolMetadata()
			if meta.Source != "" || meta.Group != "" {
				return meta
			}
		}
		orig, ok := cur.(originalToolProvider)
		if !ok {
			break
		}
		next := orig.Original()
		if next == cur {
			break
		}
		cur = next
	}
	return ToolMetadata{}
}

// WithMetadata 为任意工具附加显式 ToolMetadata，并严格保持与底层工具一致的接口能力
// （仅声明 / 仅 CallableTool / 仅 StreamableTool / 同时支持两者）以及流式偏好与可选行为接口。
func WithMetadata(t Tool, meta ToolMetadata) Tool {
	if t == nil {
		return nil
	}
	base := metadataToolBase{
		original: t,
		meta:     meta,
	}
	callable, isCallable := t.(CallableTool)
	streamable, isStreamable := t.(StreamableTool)
	switch {
	case isCallable && isStreamable:
		return &metadataCallableStreamableTool{
			metadataToolBase: base,
			callable:         callable,
			streamable:       streamable,
		}
	case isCallable:
		return &metadataCallableTool{
			metadataToolBase: base,
			callable:         callable,
		}
	case isStreamable:
		return &metadataStreamableTool{
			metadataToolBase: base,
			streamable:       streamable,
		}
	default:
		return &base
	}
}

type metadataToolBase struct {
	original Tool
	meta     ToolMetadata
}

func (w *metadataToolBase) Declaration() *Declaration {
	return w.original.Declaration()
}

func (w *metadataToolBase) ToolMetadata() ToolMetadata {
	return w.meta
}

func (w *metadataToolBase) Original() Tool {
	return w.original
}

func (w *metadataToolBase) SkipSummarization() bool {
	type skipper interface{ SkipSummarization() bool }
	if s, ok := w.original.(skipper); ok {
		return s.SkipSummarization()
	}
	return false
}

func (w *metadataToolBase) LongRunning() bool {
	type longRunner interface{ LongRunning() bool }
	if lr, ok := w.original.(longRunner); ok {
		return lr.LongRunning()
	}
	return false
}

// StreamInner 透传底层工具的流式执行偏好（如 AgentTool.StreamInner）。
// 若底层工具未实现该接口，则返回 true 以保持与未包装时一致的默认流式选择逻辑。
func (w *metadataToolBase) StreamInner() bool {
	type streamPref interface{ StreamInner() bool }
	if p, ok := w.original.(streamPref); ok {
		return p.StreamInner()
	}
	return true
}

type metadataCallableTool struct {
	metadataToolBase
	callable CallableTool
}

func (w *metadataCallableTool) Call(ctx context.Context, jsonArgs []byte) (any, error) {
	return w.callable.Call(ctx, jsonArgs)
}

type metadataStreamableTool struct {
	metadataToolBase
	streamable StreamableTool
}

func (w *metadataStreamableTool) StreamableCall(ctx context.Context, jsonArgs []byte) (*StreamReader, error) {
	return w.streamable.StreamableCall(ctx, jsonArgs)
}

type metadataCallableStreamableTool struct {
	metadataToolBase
	callable   CallableTool
	streamable StreamableTool
}

func (w *metadataCallableStreamableTool) Call(ctx context.Context, jsonArgs []byte) (any, error) {
	return w.callable.Call(ctx, jsonArgs)
}

func (w *metadataCallableStreamableTool) StreamableCall(ctx context.Context, jsonArgs []byte) (*StreamReader, error) {
	return w.streamable.StreamableCall(ctx, jsonArgs)
}
