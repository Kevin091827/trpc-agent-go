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
	"reflect"

	"trpc.group/trpc-go/trpc-agent-go/internal/messageusage"
	"trpc.group/trpc-go/trpc-agent-go/log"
)

// MessageCategory identifies the source of estimated message tokens.
type MessageCategory string

const (
	// MessageCategorySystem includes agent instructions and system guidance.
	MessageCategorySystem MessageCategory = "system"
	// MessageCategoryGlobalInstruction includes the resolved global instruction
	// and the built-in global instruction plugin.
	MessageCategoryGlobalInstruction MessageCategory = "global_instruction"
	// MessageCategoryConversation includes history, tool calls and results,
	// the current turn, summaries, preloaded memory and recalled sessions.
	MessageCategoryConversation MessageCategory = "conversation"
	// MessageCategoryOther covers messages with no reliable attribution.
	MessageCategoryOther MessageCategory = "other"
)

// MessageUsage describes one category of messages in a model request.
type MessageUsage struct {
	// Category identifies where the content came from.
	Category MessageCategory
	// Tokens is a local estimate, even when input usage is reported.
	Tokens int
	// WindowRatio is the fraction of the full window, or zero for an unknown window.
	WindowRatio float64
}

type messageTokens struct {
	system, global, conversation, other int
}

// MessageBreakdown returns a fresh slice of nonzero estimates in system,
// global instruction, conversation and other order. The rows sum to
// Estimate.MessageTokens. An absent estimate or zero total returns nil.
//
// The LLM agent records sources while building the request. Messages that
// cannot be matched after BeforeModel edits go to other. Matching covers
// message text, tool arguments and provider payloads. It does not track
// in-place edits to media buffers or provider extension maps.
//
// A standalone estimate or a snapshot decoded from JSON into a new value
// has only the aggregate and returns it as other. Serialize the rows
// separately to preserve the breakdown.
func (u ContextWindowUsage) MessageBreakdown() []MessageUsage {
	e := u.Estimate
	if e == nil || e.MessageTokens == 0 {
		return nil
	}
	n := e.messages
	if n.system+n.global+n.conversation+n.other != e.MessageTokens {
		n = messageTokens{other: e.MessageTokens}
	}
	rows := make([]MessageUsage, 0, 4)
	add := func(category MessageCategory, tokens int) {
		if tokens > 0 {
			rows = append(rows, MessageUsage{category, tokens, u.windowRatio(tokens)})
		}
	}
	add(MessageCategorySystem, n.system)
	add(MessageCategoryGlobalInstruction, n.global)
	add(MessageCategoryConversation, n.conversation)
	add(MessageCategoryOther, n.other)
	return rows
}

// Keep the range count authoritative. Unchanged conversation messages take
// the remainder, avoiding a second pass through the history tokenizer.
func (e *RequestTokenEstimate) countMessageSources(ctx context.Context, counter TokenCounter, req *Request) {
	s := messageusage.For[Request](ctx, req)
	if s == nil || e.MessageTokens <= 0 {
		return
	}
	// Keep the aggregate available if a custom counter only supports ranges.
	defer func() {
		if recover() != nil {
			log.WarnfContext(ctx, "Context message breakdown counter panicked")
		}
	}()
	before, first := systemSource(req, s)

	var n messageTokens
	remaining, next := e.MessageTokens, 0
	for i, msg := range req.Messages {
		j := i
		if s.Expected != nil {
			j = originalMessageIndex(before, req.Messages, i, next)
			if j >= 0 {
				next = j + 1
			}
		}
		if j >= 0 && msg.Role.IsValid() && msg.Role != RoleSystem {
			continue
		}
		tokens, err := counter.CountTokens(ctx, msg)
		if err != nil || tokens < 0 || tokens > remaining {
			return
		}
		remaining -= tokens
		switch {
		case j < 0 || msg.Role != RoleSystem:
			n.other += tokens
		case s.Separate && j == 0:
			n.global += tokens
		case j == first:
			if !n.splitSystem(ctx, counter, tokens, s) {
				return
			}
		default:
			n.system += tokens
		}
	}
	n.conversation += remaining
	e.messages = n
}

// The global instruction plugin can insert a separate system message in
// front of user context. Session content stays with the original system.
func systemSource(req *Request, s *messageusage.Sources[Request]) ([]Message, int) {
	if s.Expected != nil {
		req = s.Expected
	}
	for i, m := range req.Messages {
		if m.Role == RoleSystem && (i != 0 || !s.Separate) {
			return req.Messages, i
		}
	}
	return req.Messages, -1
}

// Token boundaries can cross a separator. Cap each split at the remaining
// message cost and leave the separators with the system guidance.
func (n *messageTokens) splitSystem(ctx context.Context, counter TokenCounter, tokens int, s *messageusage.Sources[Request]) bool {
	take := func(text string, dst *int) bool {
		if text == "" {
			return true
		}
		part, err := counter.CountTokens(ctx, NewSystemMessage(text))
		if err != nil || part < 0 {
			return false
		}
		part = min(part, tokens)
		*dst += part
		tokens -= part
		return true
	}
	for _, text := range s.Global {
		if !take(text, &n.global) {
			return false
		}
	}
	if !take(s.Conversation, &n.conversation) {
		return false
	}
	n.system += tokens
	return true
}

// Only accept unchanged messages at the same offset from either end.
// Each original can be consumed at most once, even for repeated text.
func originalMessageIndex(before, after []Message, i, next int) int {
	for _, j := range [...]int{i, i + len(before) - len(after)} {
		if j >= next && j < len(before) && reflect.DeepEqual(&before[j], &after[i]) {
			return j
		}
	}
	return -1
}
