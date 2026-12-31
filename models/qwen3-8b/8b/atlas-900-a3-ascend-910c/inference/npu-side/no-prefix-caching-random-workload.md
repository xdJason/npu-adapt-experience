---
type: Experience
kind: optimization
id: qwen3-8b/8b/atlas-900-a3-ascend-910c/inference/npu-side/no-prefix-caching-random-workload
title: Qwen3-8B random 无前缀复用负载关 prefix caching，rate8 P99 E2E 315.71→306.19ms
summary: A3 双 die TP=2 上 Qwen3-8B 用 random 数据集（无前缀复用）时 prefix caching 纯属每步开销，--no-enable-prefix-caching 后同口径 rate8 两轮 P99 E2E 315.71→306.19ms(-3.0%)、P99 TTFT 116.53→110.76ms、P99 TPOT 26.52→25.45ms，已采纳进最优配置；3% 接近本机 ±5% 抖动带，靠两轮加全阶梯一致性支撑，置信度中等，仅适用无前缀复用负载。
model: qwen3-8b
version: 8b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [prefix-caching, random-workload, tail-latency, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392，TP=2）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0
updated: 2026-12-30
---

## Context

- Qwen3-8B 在 A3 双 die TP=2 上以 random 数据集压测（500in/10out，开环），prompt 随机无前缀复用。
- 优化对象是 P99 E2E。prefix caching 在无前缀复用负载下命中率≈0，纯属每步维护开销。

## Analysis

- random 数据集无可复用前缀，prefix caching 的块管理/哈希每步白付。关闭可省去这部分开销。

## Change

```bash
--no-enable-prefix-caching
```

## Verification

- 原始贡献者实测，TP=2 rate8 同口径各 2 轮：P99 E2E 315.71→306.19ms(-3.0%)、P99 TTFT 116.53→110.76ms、P99 TPOT 26.52→25.45ms。已采纳进最优配置并用于全阶梯。
- 正确性：bf16 不变量未改，全部 run 1500/0 失败，输出无变更。

## Limits

- 3% 接近本机 ±5% 抖动带，单次 ±2~3% 不可信；本结论靠 2 轮 + 全阶梯一致性支撑，置信度中等。
- 仅适用无前缀复用负载；真实共享前缀流量可能反向（应开 prefix caching）。
- 在 TP=2 下测得，与并行方式无关为推断（未单独 DP 复测）。