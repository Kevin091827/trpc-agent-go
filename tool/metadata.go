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
	"fmt"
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

// WithMetadata 为任意工具附加显式 ToolMetadata，同时透传 CallableTool、StreamableTool 及常用可选行为接口。
func WithMetadata(t Tool, meta ToolMetadata) Tool {
	if t == nil {
		return nil
	}
	return &metadataWrappedTool{
		original: t,
		meta:     meta,
	}
}

type metadataWrappedTool struct {
	original Tool
	meta     ToolMetadata
}

func (w *metadataWrappedTool) Declaration() *Declaration {
	return w.original.Declaration()
}

func (w *metadataWrappedTool) ToolMetadata() ToolMetadata {
	return w.meta
}

func (w *metadataWrappedTool) Original() Tool {
	return w.original
}

func (w *metadataWrappedTool) Call(ctx context.Context, jsonArgs []byte) (any, error) {
	if callable, ok := w.original.(CallableTool); ok {
		return callable.Call(ctx, jsonArgs)
	}
	return nil, fmt.Errorf("tool is not callable")
}

func (w *metadataWrappedTool) StreamableCall(ctx context.Context, jsonArgs []byte) (*StreamReader, error) {
	if streamable, ok := w.original.(StreamableTool); ok {
		return streamable.StreamableCall(ctx, jsonArgs)
	}
	return nil, fmt.Errorf("tool is not streamable")
}

func (w *metadataWrappedTool) SkipSummarization() bool {
	type skipper interface{ SkipSummarization() bool }
	if s, ok := w.original.(skipper); ok {
		return s.SkipSummarization()
	}
	return false
}

func (w *metadataWrappedTool) LongRunning() bool {
	type longRunner interface{ LongRunning() bool }
	if lr, ok := w.original.(longRunner); ok {
		return lr.LongRunning()
	}
	return false
}
