---
type: Experience
kind: optimization
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/dp2-internal-lb-vs-external-lb
title: Qwen3.5-4B 新栈 DP=2 内部负载均衡比双实例外部 LB 高压区快 6-7% 且波动小 6 倍
summary: A3 双 die 上 Qwen3.5-4B 在 vllm-ascend 0.30.0 正式版 + CANN 9.2.1 新栈，DP=2 内部 LB 相对双实例+外部轮询 LB：rate10 P99 持平但三次波动 1.4 vs 8.5ms（小 6 倍），rate12 300.2/302.3 vs 318.2/319.9ms(-5.9%)、rate16 -7.0%；旧栈上两者无差别，收益依赖新版调度器才把 DP 内部负载均衡发挥出来，低并发相当高压区优势放大。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [dp2, load-balance, stability, tail-latency, vllm-ascend, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.5.0"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3.5-4B 在 A3 双 die 上在线服务，500in/10out 开环压测，目标 P99 E2E < 300ms 下提并发并压低波动。
- 两种双 die 组织方式对比：DP=2 内部 LB vs 双实例+外部轮询 LB。优化对象是高压区 P99 E2E 与稳定性。

## Analysis

- 旧栈（0.30.0rc2）上两者“无差别”；新栈（0.30.0 正式版 + CANN 9.2.1）调度器才真正把 DP 内部负载均衡的收益发挥出来。
- DP=2 内部 LB 由引擎统一调度两 die，比外部轮询把泊松流切成两路更均衡，高压区排队更稳。

## Change

```bash
--data-parallel-size 2 --tensor-parallel-size 1 --async-scheduling --block-size 128
```

- 其余参数同族（FULL_AND_PIECEWISE + splitting_ops、bt2048、max-num-seqs16、chunked-prefill、TASK_QUEUE_ENABLE=1）。

## Verification

- 原始贡献者实测，开环 n=rate*50、warmup80、每档 2~3 次。
- rate10：DP2 三次 288.0/289.4/288.0（均值 288.5、波动 1.4ms）vs 外部 LB 285.9/289.5/294.4（均值 289.9、波动 8.5ms）——P99 持平、波动小 6 倍。
- rate12：DP2 300.2/302.3 vs 318.2/319.9（-5.9%）；rate16：DP2 快 7.0%。
- 正确性回归：同模型同权重，仅并行拓扑变化；功能回归以同配置服务正常产出声明（未做独立逐位 A/B）。

## Limits

- 收益依赖新版调度器（0.30.0 正式版 + CANN 9.2.1）；旧栈无差别。
- random 固定长度负载；真实共享前缀流量需重测。低并发两者相当，优势在高压区。