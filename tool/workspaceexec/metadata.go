//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package workspaceexec

import "trpc.group/trpc-go/trpc-agent-go/tool"

var workspaceToolMetadata = tool.ToolMetadata{Source: tool.SourceWorkspace}

// ToolMetadata 标识 ExecTool 属于工作区执行工具。
func (*ExecTool) ToolMetadata() tool.ToolMetadata { return workspaceToolMetadata }

// ToolMetadata 标识 WriteStdinTool 属于工作区执行工具。
func (*WriteStdinTool) ToolMetadata() tool.ToolMetadata { return workspaceToolMetadata }

// ToolMetadata 标识 KillSessionTool 属于工作区执行工具。
func (*KillSessionTool) ToolMetadata() tool.ToolMetadata { return workspaceToolMetadata }

// ToolMetadata 标识 SaveArtifactTool 属于工作区执行工具。
func (*SaveArtifactTool) ToolMetadata() tool.ToolMetadata { return workspaceToolMetadata }
