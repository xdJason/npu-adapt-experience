---
type: Experience
kind: optimization
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/single-stream-tp2-over-dp2
title: Qwen3-4B 单并发长输出 TP=2 优于 DP=2，TPOT 10.36→7.50ms 与高并发 DP2 结论互斥
summary: A3 单卡双 die 上 Qwen3-4B 单并发长输出（200in/100~150out 闭环并发1）TP=2/DP=1 优于 DP=2：DP2 只有一个副本在算另一 die 全程空闲，TP2 每 token 权重搬运 7.49→3.75GiB；PSO 12 种子证实其余维度全是噪声级唯一有效项是拓扑，TPOT 10.36→7.50ms(-27.6%)、吞吐 94.7→128.4tok/s(+35.6%)、E2E150 1582→1168ms(-26.2%)，独立手工 A/B 同向；与高并发 DP2 更优结论互斥，并发形态决定 DP/TP 取舍。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [tp2, dp2, single-stream, latency, memory-bound, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9391）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3-4B（BF16，权重 7.49GiB）在 A3 单卡双 die 上做单并发长输出时延优化：200in/100~150out、闭环并发 1，目标低 TPOT/E2E。
- 优化对象是单流解码 TPOT 与 E2E。基线 DP=2+graph9。

## Analysis

- 单并发下 DP=2 只有一个副本在算、另一 die 全程空闲；TP=2 每 token 权重搬运 7.49→3.75GiB，memory-bound 主项理论减半。
- PSO 12 种子证实 MNS/MNBT/GMU/perf-mode 其余维度全是噪声级，唯一有效项是拓扑 DP2→TP2。

## Change

```bash
--tensor-parallel-size 2 --data-parallel-size 1 --max-num-seqs 42 --max-num-batched-tokens 9544 \
--gpu-memory-utilization 0.96 --performance-mode interactivity \
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48]}'
```

- 结构收益仅来自 TP2；MNS42/MNBT9544/GMU0.96 为 PSO 噪声级微调。

## Verification

- 原始贡献者实测，200in/150out、闭环并发 1、60 prompts+20 warmup、random、ignore-eos。
- TPOT 10.36→7.50ms(-27.6%，P99 10.46→7.56)、吞吐 94.7→128.4tok/s(+35.6%)、E2E150 1582→1168ms(-26.2%)；refine 复测 7.54(偏差 0.5%)；12/12 有效。
- 独立手工 A/B 同向（p22 DP2+graph9 vs p23 TP2+graph9）：TPOT 10.51→9.30(-11.5%)、E2E100 1082.99→976.47ms。
- 正确性回归：输出长度精确核验（6000/7500/9000 整除）；TP 改变累加顺序自述 bit 级不完全可复现，未做独立语义级 greedy 对比（功能回归）。

## Limits

- TTFT +26%（39.7→50ms）；高并发反转（rate32 TP2 P99 519 vs DP2 296），与高并发 DP2 互斥，见 `dp2-graph9-short-output-throughput.md`。
- 硬 SLO TPOT≤3ms 未达（2 芯片 bf16 地板≈7.5ms）；GMU0.96 贴近 OOM 边界；60 样本 P99 统计意义有限；仅单并发，4/8 并发未回归。