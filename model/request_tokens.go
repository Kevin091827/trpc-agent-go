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
	"sort"

	"trpc.group/trpc-go/trpc-agent-go/tool"
)

// RequestTokenEstimate breaks down the estimated input tokens of a [Request].
type RequestTokenEstimate struct {
	// MessageTokens includes tool calls and tool results in the history.
	MessageTokens int
	// ToolDeclarationTokens estimates the token cost of Request.Tools, including schemas.
	ToolDeclarationTokens int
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
	tokens, err := estimateToolDeclarationTokens(ctx, counter, req.Tools)
	if err != nil {
		return RequestTokenEstimate{}, err
	}
	estimate.ToolDeclarationTokens = tokens
	return estimate, nil
}

func estimateToolDeclarationTokens(
	ctx context.Context,
	counter TokenCounter,
	tools map[string]tool.Tool,
) (int, error) {
	// Sort keys before resolving potentially dynamic declarations.
	names := make([]string, 0, len(tools))
	for name := range tools {
		names = append(names, name)
	}
	sort.Strings(names)

	var total int
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return 0, err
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
			return 0, fmt.Errorf("marshal tool %q: %w", name, err)
		}
		tokens, err := counter.CountTokens(ctx, NewSystemMessage(string(raw)))
		if err != nil {
			return 0, fmt.Errorf("count tokens for tool %q: %w", name, err)
		}
		total += tokens
	}
	return total, nil
}
