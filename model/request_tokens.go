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
	"reflect"
	"slices"
	"sort"

	"trpc.group/trpc-go/trpc-agent-go/tool"
)

// RequestTokenEstimate breaks down the estimated input tokens of a [Request].
// It retains tool counts for [ContextWindowUsage.ToolDeclarationBreakdown]
// and, in LLM agent snapshots, sources for [ContextWindowUsage.MessageBreakdown].
// Only the two aggregate counts are serialized by encoding/json.
type RequestTokenEstimate struct {
	// MessageTokens includes tool calls and tool results in the history.
	MessageTokens int
	// ToolDeclarationTokens estimates the token cost of Request.Tools, including schemas.
	ToolDeclarationTokens int

	// Keep the estimate comparable and allocate rows only when requested.
	toolTokens [len(declarationKinds)]int
	messages   messageTokens
}

// This is also the display order. Keep KindOther last as the fallback
// for custom kinds that have no dedicated category.
var declarationKinds = [...]tool.Kind{
	tool.KindFunction, tool.KindMCP, tool.KindSkill, tool.KindSubAgent, tool.KindKnowledge, tool.KindOther,
}

// TotalTokens returns the combined estimate for messages and tool declarations.
func (e RequestTokenEstimate) TotalTokens() int {
	return e.MessageTokens + e.ToolDeclarationTokens
}

// EstimateRequestTokens returns a [RequestTokenEstimate] for the messages and
// tool declarations in req. A BeforeModel callback can pass the Request
// field of [BeforeModelArgs] directly.
//
// It uses counter.CountTokensRange for messages and counts each tool
// declaration as a JSON system message in tool key order. A nil counter
// selects NewSimpleTokenCounter. Nil tools and nil declarations are skipped.
// It records each declaration's kind for [ContextWindowUsage.ToolDeclarationBreakdown]
// in the same pass, using the declaration visible to the model.
//
// The caller must keep the request stable during this call. The estimate
// excludes provider-specific formatting, structured output settings and
// any subsequent message tailoring. On error, including a nil request,
// the estimate is zero.
func EstimateRequestTokens(ctx context.Context, counter TokenCounter, req *Request) (RequestTokenEstimate, error) {
	if req == nil {
		return RequestTokenEstimate{}, fmt.Errorf("nil request")
	}
	if err := ctx.Err(); err != nil {
		return RequestTokenEstimate{}, err
	}
	if counter == nil {
		counter = NewSimpleTokenCounter()
	}
	var estimate RequestTokenEstimate
	if n := len(req.Messages); n > 0 {
		tokens, err := counter.CountTokensRange(ctx, req.Messages, 0, n)
		if err != nil {
			return RequestTokenEstimate{}, fmt.Errorf("count message tokens: %w", err)
		}
		estimate.MessageTokens = tokens
	}
	if err := estimate.countToolDeclarations(ctx, counter, req.Tools); err != nil {
		return RequestTokenEstimate{}, err
	}
	estimate.countMessageSources(ctx, counter, req)
	return estimate, nil
}

func (e *RequestTokenEstimate) countToolDeclarations(
	ctx context.Context,
	counter TokenCounter,
	tools map[string]tool.Tool,
) error {
	// Sort keys before resolving potentially dynamic declarations.
	names := make([]string, 0, len(tools))
	for name := range tools {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return err
		}
		t := tools[name]
		if v := reflect.ValueOf(t); !v.IsValid() || (v.Kind() == reflect.Pointer && v.IsNil()) {
			continue
		}
		decl := t.Declaration()
		if decl == nil {
			continue
		}
		raw, err := json.Marshal(decl)
		if err != nil {
			return fmt.Errorf("marshal tool %q: %w", name, err)
		}
		tokens, err := counter.CountTokens(ctx, NewSystemMessage(string(raw)))
		if err != nil {
			return fmt.Errorf("count tokens for tool %q: %w", name, err)
		}
		e.ToolDeclarationTokens += tokens
		i := slices.Index(declarationKinds[:], tool.KindOf(t))
		if i < 0 {
			i = len(declarationKinds) - 1
		}
		e.toolTokens[i] += tokens
	}
	return nil
}
