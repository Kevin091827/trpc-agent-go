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
	// MessageCategorySkills includes skill overviews, guidance, loaded bodies
	// and selected documents, including those rendered into tool results.
	MessageCategorySkills MessageCategory = "skills"
	// MessageCategoryPlugin covers identifiable messages added by Runner plugins.
	MessageCategoryPlugin MessageCategory = "plugin"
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
	system, global, skills, plugin, conversation, other int
}

// MessageBreakdown returns a fresh slice of nonzero estimates in system,
// global instruction, skills, plugin, conversation and other order. The rows
// sum to Estimate.MessageTokens. An absent estimate or zero total returns nil.
//
// The LLM agent records sources while building the request. Runner plugins
// get credit for unambiguous insertions that preserve the original messages
// in order. Unmatched BeforeModel edits go to other. Matching covers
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
	if n.system+n.global+n.skills+n.plugin+n.conversation+n.other != e.MessageTokens {
		n = messageTokens{other: e.MessageTokens}
	}
	rows := make([]MessageUsage, 0, 6)
	add := func(category MessageCategory, tokens int) {
		if tokens > 0 {
			rows = append(rows, MessageUsage{category, tokens, u.windowRatio(tokens)})
		}
	}
	add(MessageCategorySystem, n.system)
	add(MessageCategoryGlobalInstruction, n.global)
	add(MessageCategorySkills, n.skills)
	add(MessageCategoryPlugin, n.plugin)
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
		category, skill := messageSource(s, j, msg.Role)
		if category == MessageCategoryConversation {
			continue
		}
		tokens, err := counter.CountTokens(ctx, msg)
		if err != nil || tokens < 0 || tokens > remaining {
			return
		}
		remaining -= tokens
		switch category {
		case MessageCategoryPlugin:
			n.plugin += tokens
		case MessageCategoryOther:
			n.other += tokens
		case MessageCategoryGlobalInstruction:
			n.global += tokens
		case MessageCategorySkills, MessageCategorySystem:
			var merged *messageusage.Sources[Request]
			if j == first {
				merged = s
			}
			if !n.splitMessage(ctx, counter, msg.Role, tokens, skill, merged) {
				return
			}
		}
	}
	n.conversation += remaining
	e.messages = n
}

// messageSource walks back through plugin insertions to the processor index.
// A skill result can share its host message with other text.
func messageSource(s *messageusage.Sources[Request], index int, role Role) (MessageCategory, string) {
	if index < 0 || !role.IsValid() {
		return MessageCategoryOther, ""
	}
	if s.PrePluginIndexes != nil {
		index = s.PrePluginIndexes[index]
		if index < 0 {
			return MessageCategoryPlugin, ""
		}
	}
	if s.Separate {
		if index == 0 {
			return MessageCategoryGlobalInstruction, ""
		}
		index--
	}
	if role == RoleSystem {
		return MessageCategorySystem, s.SkillResults[index]
	}
	if text := s.SkillResults[index]; text != "" {
		return MessageCategorySkills, text
	}
	return MessageCategoryConversation, ""
}

func systemSource(req *Request, s *messageusage.Sources[Request]) ([]Message, int) {
	if s.Expected != nil {
		req = s.Expected
	}
	for i, m := range req.Messages {
		if m.Role != RoleSystem {
			continue
		}
		if category, _ := messageSource(s, i, m.Role); category == MessageCategorySystem {
			return req.Messages, i
		}
	}
	return req.Messages, -1
}

// Token boundaries can cross separators. Cap each part at the remaining
// cost of its host. Only the original first system message has merged sources.
func (n *messageTokens) splitMessage(
	ctx context.Context, counter TokenCounter, role Role, tokens int,
	skillResult string, merged *messageusage.Sources[Request],
) bool {
	take := func(text string, dst *int) bool {
		if text == "" {
			return true
		}
		part, err := counter.CountTokens(ctx, Message{Role: role, Content: text})
		if err != nil || part < 0 {
			return false
		}
		part = min(part, tokens)
		*dst += part
		tokens -= part
		return true
	}
	if merged != nil {
		for _, text := range merged.Global {
			if !take(text, &n.global) {
				return false
			}
		}
		for _, text := range merged.Skills {
			if !take(text, &n.skills) {
				return false
			}
		}
		if !take(merged.Conversation, &n.conversation) {
			return false
		}
	}
	if !take(skillResult, &n.skills) {
		return false
	}
	if role == RoleSystem {
		n.system += tokens
	} else {
		n.conversation += tokens
	}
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
