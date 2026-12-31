//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2027 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package tool

import "reflect"

// Kind describes what a tool does, independently of how it was registered.
// For example, an MCP tool exposed by a plugin still has [KindMCP].
type Kind string

const (
	// KindFunction identifies ordinary and streaming function tools.
	KindFunction Kind = "function"
	// KindMCP identifies tools exposed by an MCP server.
	KindMCP Kind = "mcp"
	// KindSkill identifies tools for loading and running skills.
	KindSkill Kind = "skill"
	// KindSubAgent identifies tools for calling or transferring to agents.
	KindSubAgent Kind = "subagent"
	// KindKnowledge identifies knowledge retrieval tools.
	KindKnowledge Kind = "knowledge"
	// KindOther groups tools without a known category.
	KindOther Kind = "other"
)

// KindProvider optionally classifies a [Tool] without inspecting its declaration.
// ToolKind should be safe for concurrent use and have no side effects.
type KindProvider interface {
	ToolKind() Kind
}

// KindOf returns the kind supplied by t, or [KindOther] for a nil tool,
// a tool without a [KindProvider], or an empty kind.
func KindOf(t Tool) Kind {
	provider, ok := t.(KindProvider)
	if !ok {
		return KindOther
	}
	if v := reflect.ValueOf(provider); v.Kind() == reflect.Pointer && v.IsNil() {
		return KindOther
	}
	if kind := provider.ToolKind(); kind != "" {
		return kind
	}
	return KindOther
}
