//
// Tencent is pleased to support the open source community by making
// trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//

// Package failover provides a model.Model wrapper that falls back across
// candidates before the first non-error chunk is emitted.
package failover

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"sync"

	"trpc.group/trpc-go/trpc-agent-go/internal/jsonmap"
	"trpc.group/trpc-go/trpc-agent-go/model"
	"trpc.group/trpc-go/trpc-agent-go/tool"
)

// failoverModel wraps multiple candidate models and falls back before the
// first non-error chunk is observed.
type failoverModel struct {
	candidates []model.Model
}

// New creates a failover model wrapper.
func New(opts ...Option) (model.Model, error) {
	options := options{}
	for _, opt := range opts {
		opt(&options)
	}
	if len(options.candidates) == 0 {
		return nil, errors.New("failover: at least one candidate model is required")
	}
	candidates := make([]model.Model, 0, len(options.candidates))
	for i, candidate := range options.candidates {
		if candidate == nil {
			return nil, fmt.Errorf("failover: candidate model at index %d is nil", i)
		}
		candidates = append(candidates, candidate)
	}
	return &failoverModel{candidates: candidates}, nil
}

// Info returns the primary candidate model info.
func (m *failoverModel) Info() model.Info {
	return m.candidates[0].Info()
}

// GenerateContent implements the model.Model interface.
func (m *failoverModel) GenerateContent(
	ctx context.Context,
	request *model.Request,
) (<-chan *model.Response, error) {
	seq, err := m.GenerateContentIter(ctx, request)
	if err != nil {
		return nil, err
	}
	responseChan := make(chan *model.Response, 1)
	go func() {
		defer close(responseChan)
		seq(func(resp *model.Response) bool {
			if resp == nil {
				return true
			}
			select {
			case responseChan <- resp.Clone():
				return true
			case <-ctx.Done():
				return false
			}
		})
	}()
	return responseChan, nil
}

// GenerateContentIter implements the model.IterModel interface.
func (m *failoverModel) GenerateContentIter(
	ctx context.Context,
	request *model.Request,
) (model.Seq[*model.Response], error) {
	if request == nil {
		return nil, errors.New("request cannot be nil")
	}
	var tracker *actualCallTracker
	if model.HasActualCallReporter(ctx) {
		tracker = &actualCallTracker{}
	}
	initialAttempt, err := m.prepareAttempt(ctx, request, 0, nil, tracker)
	if err != nil {
		return nil, err
	}
	if tracker == nil {
		return func(yield func(*model.Response) bool) {
			m.runAttempts(ctx, request, initialAttempt, nil, yield)
		}, nil
	}
	return func(yield func(*model.Response) bool) {
		m.runAttempts(ctx, request, initialAttempt, tracker, yield)
	}, nil
}

type actualCallTracker struct {
	current *actualCallCapture
}

type actualCallCapture struct {
	mu           sync.Mutex
	candidateReq *model.Request
	isIter       bool
	chanClosed   bool
	reportedReq  bool
	model        model.Model
	req          *model.Request
}

func freezeActualRequest(req *model.Request) *model.Request {
	if req == nil {
		return nil
	}
	frozen := &model.Request{
		Messages: model.CloneMessagesSnapshot(req.Messages),
	}
	if req.Tools != nil {
		frozen.Tools = make(map[string]tool.Tool, len(req.Tools))
		for name, t := range req.Tools {
			frozen.Tools[name] = t
		}
	}
	return frozen
}

func sameModelRef(a, b model.Model) bool {
	if a == nil || b == nil {
		return a == b
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if va.Type() != vb.Type() {
		return false
	}
	if va.Kind() == reflect.Pointer {
		return va.Pointer() == vb.Pointer()
	}
	if va.Comparable() && vb.Comparable() {
		return a == b
	}
	return a.Info() == b.Info()
}

// capture 在嵌套包装模型或主动上报模型回调时立即冻结不可变请求快照（含 Messages 与 Tools）。
// 允许同一获胜模型先上报模型信息、待其异步 channel 正常关闭后再补交冻结请求。
func (c *actualCallCapture) capture(m model.Model, req *model.Request) {
	if c == nil || m == nil {
		return
	}
	frozen := freezeActualRequest(req)
	c.mu.Lock()
	if c.model == nil {
		c.model = m
		c.req = frozen
	} else if sameModelRef(c.model, m) && c.req == nil && frozen != nil {
		c.req = frozen
	}
	c.mu.Unlock()
}

func (c *actualCallCapture) markChannelClosed() {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.chanClosed = true
	c.mu.Unlock()
}

// resolveOnFirstChunk 在收到首个非错误分片时解析获胜候选：
//   - 若候选已通过 ReportActualCall 主动上报，直接返回已冻结快照；
//   - 若候选为同步 IterModel，在当前 yield 回调内同步冻结 candidateReq；
//   - 若候选为未主动上报的异步 channel 模型，此时 channel 尚未关闭，只上报模型不碰可变 candidateReq，避免数据竞争。
func (c *actualCallCapture) resolveOnFirstChunk(fallbackModel model.Model) (model.Model, *model.Request) {
	c.mu.Lock()
	m, req, isIter := c.model, c.req, c.isIter
	if m != nil {
		if req != nil {
			c.reportedReq = true
		}
		c.mu.Unlock()
		return m, req
	}
	if !isIter {
		c.mu.Unlock()
		return fallbackModel, nil
	}
	c.mu.Unlock()

	frozen := freezeActualRequest(c.candidateReq)
	c.mu.Lock()
	if c.model == nil {
		c.model = fallbackModel
		c.req = frozen
		c.reportedReq = true
	}
	resModel, resReq := c.model, c.req
	c.mu.Unlock()
	return resModel, resReq
}

// resolveAfterStream 在获胜候选流结束后补报快照：
//   - 对嵌套包装模型，若其内部在 channel 关闭后补报了冻结请求，向上透传；
//   - 对未主动上报的异步 channel 模型，仅在 responseChan 正常关闭（已建立 happens-before 边界）后才安全冻结 candidateReq。
func (c *actualCallCapture) resolveAfterStream(fallbackModel model.Model) (model.Model, *model.Request) {
	c.mu.Lock()
	if c.reportedReq {
		c.mu.Unlock()
		return nil, nil
	}
	if c.model != nil && c.req != nil {
		c.reportedReq = true
		m, req := c.model, c.req
		c.mu.Unlock()
		return m, req
	}
	if c.model != nil || c.isIter || !c.chanClosed {
		c.mu.Unlock()
		return nil, nil
	}
	c.mu.Unlock()

	frozen := freezeActualRequest(c.candidateReq)
	c.mu.Lock()
	if !c.reportedReq && c.model == nil {
		c.model = fallbackModel
		c.req = frozen
		c.reportedReq = true
		c.mu.Unlock()
		return fallbackModel, frozen
	}
	c.mu.Unlock()
	return nil, nil
}

type attempt struct {
	index     int
	candidate model.Model
	seq       model.Seq[*model.Response]
	failures  []failureRecord
	cancel    context.CancelFunc
}

func (m *failoverModel) prepareAttempt(
	ctx context.Context,
	request *model.Request,
	startIndex int,
	failures []failureRecord,
	tracker *actualCallTracker,
) (*attempt, error) {
	currentFailures := append([]failureRecord(nil), failures...)
	for i := startIndex; i < len(m.candidates); i++ {
		candidateRequest, err := cloneRequest(request)
		if err != nil {
			return nil, err
		}
		attemptCtx, cancel := context.WithCancel(ctx)
		// 仅在上游开启上下文用量统计时注入隔离回调，关闭态保持零额外分配与零结构体膨胀。
		var (
			actual *actualCallCapture
			seq    model.Seq[*model.Response]
		)
		if tracker != nil {
			actual = &actualCallCapture{candidateReq: candidateRequest}
			attemptCtx = model.WithActualCallReporter(attemptCtx, actual.capture)
			seq, err = sequenceForCandidateTracked(attemptCtx, m.candidates[i], candidateRequest, actual)
		} else {
			seq, err = sequenceForCandidate(attemptCtx, m.candidates[i], candidateRequest)
		}
		if err == nil {
			if tracker != nil {
				tracker.current = actual
			}
			return &attempt{
				index:     i,
				candidate: m.candidates[i],
				seq:       seq,
				failures:  currentFailures,
				cancel:    cancel,
			}, nil
		}
		cancel()
		currentFailures = appendFailure(
			currentFailures,
			m.candidates[i].Info().Name,
			err.Error(),
			"",
		)
	}
	return nil, newFailureError(currentFailures)
}

func (m *failoverModel) runAttempts(
	ctx context.Context,
	request *model.Request,
	initialAttempt *attempt,
	tracker *actualCallTracker,
	yield func(*model.Response) bool,
) {
	currentAttempt := initialAttempt
	seenFirstNonErrorChunk := false
	for currentAttempt != nil {
		var nextAttempt *attempt
		currentAttempt.seq(func(resp *model.Response) bool {
			if resp == nil {
				return true
			}
			cloned := resp.Clone()
			if seenFirstNonErrorChunk {
				return yield(cloned)
			}
			if !hasFailoverResponseError(cloned) {
				seenFirstNonErrorChunk = true
				if tracker != nil && tracker.current != nil {
					winnerModel, winnerReq := tracker.current.resolveOnFirstChunk(
						currentAttempt.candidate,
					)
					model.ReportActualCall(ctx, winnerModel, winnerReq)
				}
				return yield(cloned)
			}
			failures := appendFailure(
				currentAttempt.failures,
				currentAttempt.candidate.Info().Name,
				cloned.Error.Message,
				cloned.Error.Type,
			)
			if currentAttempt.index == len(m.candidates)-1 {
				if len(currentAttempt.failures) == 0 {
					return yield(cloned)
				}
				yield(buildFailureResponse(failures))
				return false
			}
			preparedAttempt, err := m.prepareAttempt(
				ctx,
				request,
				currentAttempt.index+1,
				failures,
				tracker,
			)
			if err != nil {
				yield(buildFailureResponse(failuresFromError(err, failures)))
				return false
			}
			nextAttempt = preparedAttempt
			return false
		})
		if seenFirstNonErrorChunk && tracker != nil && tracker.current != nil {
			if winnerModel, winnerReq := tracker.current.resolveAfterStream(currentAttempt.candidate); winnerModel != nil && winnerReq != nil {
				model.ReportActualCall(ctx, winnerModel, winnerReq)
			}
		}
		if currentAttempt.cancel != nil {
			currentAttempt.cancel()
		}
		if nextAttempt == nil {
			return
		}
		currentAttempt = nextAttempt
	}
}

func sequenceForCandidate(
	ctx context.Context,
	candidate model.Model,
	request *model.Request,
) (model.Seq[*model.Response], error) {
	if iterModel, ok := candidate.(model.IterModel); ok {
		seq, err := iterModel.GenerateContentIter(ctx, request)
		if err != nil {
			return nil, err
		}
		if seq == nil {
			return nil, fmt.Errorf("candidate model %q returned nil response sequence", candidate.Info().Name)
		}
		return seq, nil
	}
	responseChan, err := candidate.GenerateContent(ctx, request)
	if err != nil {
		return nil, err
	}
	if responseChan == nil {
		return nil, fmt.Errorf("candidate model %q returned nil response channel", candidate.Info().Name)
	}
	return func(yield func(*model.Response) bool) {
		for response := range responseChan {
			if !yield(response) {
				return
			}
		}
	}, nil
}

func sequenceForCandidateTracked(
	ctx context.Context,
	candidate model.Model,
	request *model.Request,
	actual *actualCallCapture,
) (model.Seq[*model.Response], error) {
	if iterModel, ok := candidate.(model.IterModel); ok {
		actual.isIter = true
		seq, err := iterModel.GenerateContentIter(ctx, request)
		if err != nil {
			return nil, err
		}
		if seq == nil {
			return nil, fmt.Errorf("candidate model %q returned nil response sequence", candidate.Info().Name)
		}
		return seq, nil
	}
	responseChan, err := candidate.GenerateContent(ctx, request)
	if err != nil {
		return nil, err
	}
	if responseChan == nil {
		return nil, fmt.Errorf("candidate model %q returned nil response channel", candidate.Info().Name)
	}
	return func(yield func(*model.Response) bool) {
		for response := range responseChan {
			if !yield(response) {
				return
			}
		}
		actual.markChannelClosed()
	}, nil
}

func cloneRequest(request *model.Request) (*model.Request, error) {
	payload, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}
	var cloned model.Request
	if err := json.Unmarshal(payload, &cloned); err != nil {
		return nil, fmt.Errorf("unmarshal request: %w", err)
	}
	cloned.ExtraFields = jsonmap.Clone(request.ExtraFields)
	if len(request.Tools) > 0 {
		cloned.Tools = make(map[string]tool.Tool, len(request.Tools))
		for name, toolImpl := range request.Tools {
			cloned.Tools[name] = toolImpl
		}
	}
	return &cloned, nil
}

func hasFailoverResponseError(response *model.Response) bool {
	if response == nil || response.Error == nil {
		return false
	}
	return response.Error.Message != "" ||
		response.Error.Type != "" ||
		response.Error.Param != nil ||
		response.Error.Code != nil
}
