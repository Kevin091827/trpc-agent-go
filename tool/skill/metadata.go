//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package skill

import "trpc.group/trpc-go/trpc-agent-go/tool"

var skillToolMetadata = tool.ToolMetadata{Source: tool.SourceSkill}

// ToolMetadata 标识 LoadTool 属于内置 Skill 工具。
func (*LoadTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 ListDocsTool 属于内置 Skill 工具。
func (*ListDocsTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 SelectDocsTool 属于内置 Skill 工具。
func (*SelectDocsTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 RunTool 属于内置 Skill 工具。
func (*RunTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 ExecTool 属于内置 Skill 工具。
func (*ExecTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 WriteStdinTool 属于内置 Skill 工具。
func (*WriteStdinTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 PollSessionTool 属于内置 Skill 工具。
func (*PollSessionTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }

// ToolMetadata 标识 KillSessionTool 属于内置 Skill 工具。
func (*KillSessionTool) ToolMetadata() tool.ToolMetadata { return skillToolMetadata }
