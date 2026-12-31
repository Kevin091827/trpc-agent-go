//
// Tencent is pleased to support the open source community by making trpc-agent-go available.
//
// Copyright (C) 2025 Tencent.  All rights reserved.
//
// trpc-agent-go is licensed under the Apache License Version 2.0.
//
//

package agent

import "trpc.group/trpc-go/trpc-agent-go/model"

const (
	contextUsageLatestStateKey  = "__trpc_agent_internal_context_usage_latest__"
	contextUsageHistoryStateKey = "__trpc_agent_internal_context_usage_history__"
)

// ContextUsageConfig 控制每次 LLM 调用的上下文窗口占用追踪配置。
// 默认关闭，确保未开启时对主链路零额外开销。
type ContextUsageConfig struct {
	// Enabled 是否开启分段来源追踪与上下文占用快照计算。
	Enabled bool
	// TokenCounter 用于估算各分段及工具定义的 Token 数；为 nil 时默认使用 model.NewSimpleTokenCounter()。
	TokenCounter model.TokenCounter
	// CalibrationMode 控制本地估算值与模型真实 PromptTokens 的对齐方式；默认 model.CalibrationModeOverhead。
	CalibrationMode model.CalibrationMode
	// EmitEvent 是否将序列化后的 ContextWindowUsage 附加到最终 LLM 响应事件的 Extensions[event.ContextUsageExtensionKey] 中。
	EmitEvent bool
	// Callback 每次产出上下文占用快照时触发的回调函数。
	// 默认仅在 after_model 校准完成后触发；如需同时接收 before_model 快照，可开启 IncludeBeforeModel。
	Callback model.ContextUsageCallback
	// IncludeBeforeModel 是否同时在调用模型前（before_model 阶段）触发 Callback。
	IncludeBeforeModel bool

	// 记录哪些选项被调用方显式设置，确保 Run 级覆盖不会误重置 Agent 级配置，且显式 false 能关闭对应开关。
	calibrationModeSet    bool
	emitEventSet          bool
	includeBeforeModelSet bool
}

// ContextUsageOption 用于配置 ContextUsageConfig 的函数式选项。
type ContextUsageOption func(*ContextUsageConfig)

// NewContextUsageConfig 构造一个默认开启的 ContextUsageConfig。
func NewContextUsageConfig(opts ...ContextUsageOption) ContextUsageConfig {
	cfg := ContextUsageConfig{
		Enabled: true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// WithContextUsageTokenCounter 注入自定义 Token 计数器（例如 model/tiktoken.Counter）。
func WithContextUsageTokenCounter(counter model.TokenCounter) ContextUsageOption {
	return func(cfg *ContextUsageConfig) {
		cfg.TokenCounter = counter
	}
}

// WithContextUsageCalibrationMode 设置本地估算与模型真实 Usage.PromptTokens 的校准模式。
func WithContextUsageCalibrationMode(mode model.CalibrationMode) ContextUsageOption {
	return func(cfg *ContextUsageConfig) {
		if mode != "" {
			cfg.CalibrationMode = mode
			cfg.calibrationModeSet = true
		}
	}
}

// WithContextUsageCallback 注册接收 ContextWindowUsage 快照的回调函数。
func WithContextUsageCallback(cb model.ContextUsageCallback) ContextUsageOption {
	return func(cfg *ContextUsageConfig) {
		cfg.Callback = cb
	}
}

// WithContextUsageEmitEvent 控制是否将 ContextWindowUsage 写入 LLM 响应事件的 Extensions 中。
func WithContextUsageEmitEvent(enable bool) ContextUsageOption {
	return func(cfg *ContextUsageConfig) {
		cfg.EmitEvent = enable
		cfg.emitEventSet = true
	}
}

// WithContextUsageBeforeModelCallback 控制是否在 before_model 阶段也触发 Callback。
func WithContextUsageBeforeModelCallback(enable bool) ContextUsageOption {
	return func(cfg *ContextUsageConfig) {
		cfg.IncludeBeforeModel = enable
		cfg.includeBeforeModelSet = true
	}
}

// WithContextUsageTracking 为本次 Run 开启上下文窗口占用追踪。
func WithContextUsageTracking(opts ...ContextUsageOption) RunOption {
	return func(runOpts *RunOptions) {
		cfg := NewContextUsageConfig(opts...)
		runOpts.ContextUsage = &cfg
	}
}

// ContextUsageConfigFromRunOptions 安全读取 RunOptions 中的上下文用量追踪配置；
// 未开启（指针为 nil）时零分配返回零值配置。
func ContextUsageConfigFromRunOptions(opts *RunOptions) ContextUsageConfig {
	if opts == nil || opts.ContextUsage == nil {
		return ContextUsageConfig{}
	}
	return *opts.ContextUsage
}

// MergeContextUsageConfig 合并 Agent 级默认配置与单次 Run 级覆盖配置。
// 仅覆盖 Run 级显式设置的字段（支持用显式 false 关闭 Agent 级开启的开关），合并完成后再填充默认值。
func MergeContextUsageConfig(base, override ContextUsageConfig) ContextUsageConfig {
	if !override.Enabled {
		if base.Enabled && base.CalibrationMode == "" {
			base.CalibrationMode = model.CalibrationModeOverhead
		}
		return base
	}
	merged := base
	merged.Enabled = true
	if override.TokenCounter != nil {
		merged.TokenCounter = override.TokenCounter
	}
	if override.calibrationModeSet || (override.CalibrationMode != "" && !base.calibrationModeSet && base.CalibrationMode == "") {
		merged.CalibrationMode = override.CalibrationMode
		merged.calibrationModeSet = true
	}
	if override.emitEventSet || (!base.emitEventSet && override.EmitEvent) {
		merged.EmitEvent = override.EmitEvent
		merged.emitEventSet = true
	}
	if override.Callback != nil {
		merged.Callback = override.Callback
	}
	if override.includeBeforeModelSet || (!base.includeBeforeModelSet && override.IncludeBeforeModel) {
		merged.IncludeBeforeModel = override.IncludeBeforeModel
		merged.includeBeforeModelSet = true
	}
	if merged.CalibrationMode == "" {
		merged.CalibrationMode = model.CalibrationModeOverhead
	}
	return merged
}

// RecordContextUsage 将最新的 ContextWindowUsage 快照记录到 Invocation 状态中并更新调用历史。
// 若历史中已存在相同 LLMCallIndex 的记录（如 before_model 升级为 after_model），则原地替换而非重复追加。
func RecordContextUsage(inv *Invocation, usage *model.ContextWindowUsage) {
	if inv == nil || usage == nil {
		return
	}
	snapshot := usage.Clone()
	inv.SetState(contextUsageLatestStateKey, snapshot)

	history, _ := GetStateValue[[]*model.ContextWindowUsage](inv, contextUsageHistoryStateKey)
	updated := make([]*model.ContextWindowUsage, len(history), len(history)+1)
	copy(updated, history)

	replaced := false
	if snapshot.LLMCallIndex > 0 {
		for i := len(updated) - 1; i >= 0; i-- {
			if updated[i] != nil && updated[i].LLMCallIndex == snapshot.LLMCallIndex {
				updated[i] = snapshot
				replaced = true
				break
			}
		}
	}
	if !replaced {
		updated = append(updated, snapshot)
	}
	inv.SetState(contextUsageHistoryStateKey, updated)
}

// LatestContextUsage 返回 Invocation 上最近一次记录的 ContextWindowUsage 快照拷贝。
func LatestContextUsage(inv *Invocation) (*model.ContextWindowUsage, bool) {
	if inv == nil {
		return nil, false
	}
	usage, ok := GetStateValue[*model.ContextWindowUsage](inv, contextUsageLatestStateKey)
	if !ok || usage == nil {
		return nil, false
	}
	return usage.Clone(), true
}

// ContextUsageHistory 按 LLM 调用顺序返回 Invocation 期间记录的所有 ContextWindowUsage 快照拷贝。
func ContextUsageHistory(inv *Invocation) []*model.ContextWindowUsage {
	if inv == nil {
		return nil
	}
	history, ok := GetStateValue[[]*model.ContextWindowUsage](inv, contextUsageHistoryStateKey)
	if !ok || len(history) == 0 {
		return nil
	}
	out := make([]*model.ContextWindowUsage, len(history))
	for i, item := range history {
		out[i] = item.Clone()
	}
	return out
}

// SetContextUsageCollector 以无锁原子方式设置当前 Invocation 活跃的上下文用量收集器（传 nil 表示清理）。
func (inv *Invocation) SetContextUsageCollector(c any) {
	if inv == nil {
		return
	}
	if c == nil {
		inv.contextUsageCollector.Store(nil)
		return
	}
	v := c
	inv.contextUsageCollector.Store(&v)
}

// ContextUsageCollector 无锁读取当前 Invocation 活跃的上下文用量收集器；未开启时直接返回 nil。
func (inv *Invocation) ContextUsageCollector() any {
	if inv == nil {
		return nil
	}
	p := inv.contextUsageCollector.Load()
	if p == nil {
		return nil
	}
	return *p
}
