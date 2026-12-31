//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package skill

import "trpc.group/trpc-go/trpc-agent-go/tool"

// ToolKind identifies skill loading as a skill operation.
func (*LoadTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind groups document discovery with the parent skill.
func (*ListDocsTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind groups document selection with the parent skill.
func (*SelectDocsTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind identifies non-interactive skill execution.
func (*RunTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind identifies interactive skill execution.
func (*ExecTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind groups session input with skill execution.
func (*WriteStdinTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind groups session polling with skill execution.
func (*PollSessionTool) ToolKind() tool.Kind { return tool.KindSkill }

// ToolKind groups session termination with skill execution.
func (*KillSessionTool) ToolKind() tool.Kind { return tool.KindSkill }
