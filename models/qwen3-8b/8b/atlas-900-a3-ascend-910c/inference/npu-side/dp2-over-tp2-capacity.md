---
type: Experience
kind: optimization
id: qwen3-8b/8b/atlas-900-a3-ascend-910c/inference/npu-side/dp2-over-tp2-capacity
title: Qwen3-8B 短输出高并发 DP=2/TP=1 优于 TP=2 单副本，达标并发 6→9 req/s
summary: A3 单卡双 die 上 Qwen3-8B 短输出高并发（500in/10out 开环 P99<300ms）DP=2/TP=1 优于 TP=2：TP=2 每步 2 次 allreduce 且所有请求挤一条流水线，DP=2 每副本读全量 16.4GB 权重但零 allreduce、排队压力减半，净收益为正；达标并发 6→9 req/s(+50%)，rate8 P99 332.74→297.25ms(worst of 283.61/289.57/297.25,-10.7%)、rate12 385.05→333.81(-13.3%)，rate9 P99 TPOT 23.90 优于 TP2 rate10 28.62；rate1 单流时 TP2 反而快 13.5% 见 Limits。
model: qwen3-8b
version: 8b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [dp2, tp2, allreduce, throughput, capacity, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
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

- Qwen3-8B（dense GQA，bf16，约 16GB）在 A3 单卡双 die 上在线服务，目标 500in/10out 开环 P99 E2E < 300ms 下尽量提达标并发。
- 优化对象是达标并发档位与 P99 E2E。TP=2 单副本最高稳定 6 req/s。

## Analysis

- TP=2 每 decode 步 2 次跨 die allreduce，且两 die 共享一份副本，所有请求 prefill 挤同一条流水线。
- DP=2/TP=1 每 die 一个完整副本：零 allreduce、每副本只承担一半负载（rate9 时每副本 4.5 req/s），排队压力减半。代价是每副本读全量 16.4GB 权重（TP=2 每 die 仅 8.2GB），但实测 P99 TPOT 23.9ms 反优于 TP=2 的 27.05ms——去掉 allreduce 完全抵掉权重搬运代价。

## Change

```bash
--data-parallel-size 2 --tensor-parallel-size 1 \
--gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-seqs 64 --max-num-batched-tokens 16384 \
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --no-enable-prefix-caching
```

## Verification

- 原始贡献者实测，开环 n=1500、warmup80、每档 2~3 次取最差。
- 达标并发 6→9 req/s(+50%)；rate8 P99 332.74→297.25ms(worst of 283.61/289.57/297.25,-10.7%)；rate9 292.62/294.49 两次达标；rate12 385.05→333.81(-13.3%)；rate9 P99 TPOT 23.90 vs TP2 rate10 28.62。全部 1500/1500 成功。
- 正确性回归：bf16 精度不变量未改，全部 run 1500/0 失败 + 输出长度自检（功能回归；未做独立语义级 greedy 对比）。

## Limits

- rate1 单流时 TP2 反而快 13.5%（191.47 vs 217.27）：单流延迟 KPI 选 TP2，容量 KPI 选 DP2。
- bf16 短输出场景；30 req/s 目标仍未达。换量化权重后 DP/TP 相对优势需重比。
- 与 Qwen3-4B 高并发 DP2 结论同向，但 8B 用 FULL_DECODE_ONLY（4B 用 FULL_AND_PIECEWISE），模式选择见 `ee1023-full-decode-only-dual-die.md`。