---
type: Experience
kind: optimization
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/dp2-graph9-short-output-throughput
title: Qwen3-4B 短输出高并发 DP=2 加 9 档图捕获优于 TP=2，达标档位 20→26 且 P99 E2E -60%
summary: A3 单卡双 die 上 Qwen3-4B 短输出高并发（500in/10out 开环 P99 E2E<300ms worst-of-N）场景 DP=2/TP=1 优于 TP=2：每 die 一个完整实例零跨 die allreduce（profiling 证实 DP2 全程 0 个 HCCL 算子），叠加 FULL_AND_PIECEWISE 9 档图捕获削减每步下发开销；相对 TP2 无图基线 rate20 P99 E2E 666.22→266.98ms(-60%)、P99 TPOT 56.09→21.55ms(-62%)，稳定达标档位 20→26（rate26 五次 worst 291.90ms、1500/1500、25.93 req/s），单并发长输出场景结论反转见 Limits。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [dp2, tp2, cudagraph, throughput, tail-latency, allreduce, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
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

- Qwen3-4B（dense GQA，BF16 未量化，权重 7.49GiB）在 A3 单卡双 die 上在线服务，目标短输出高并发：500in/10out、开环到达率、P99 E2E < 300ms（worst-of-N）下尽量提达标档位。
- 优化对象是达标并发档位与 P99 E2E/TPOT。基线 TP=2 无图 rate20 P99 E2E 666.22ms。

## Analysis

- TP=2 每层两次跨 die allreduce，集合通信开销远超算力收益；profiling 证实 DP=2 全程 0 个 HCCL 算子。
- 2x2 消融（同口径 rate32 单次）：TP2 无图 629.3 / TP2+图 519.4 / DP2 无图 529.5 / DP2+图9 296.1ms。DP 消除 allreduce（−16%），图捕获削减每步下发开销，二者叠加大于单独使用。
- 图捕获档位须精简到 9 档（默认 19 档 EE1023 崩，见 `ee1023-graph-capture-stream-quota.md`）。

## Change

```bash
--data-parallel-size 2 --tensor-parallel-size 1 \
--max-model-len 4096 --gpu-memory-utilization 0.80 --max-num-seqs 128 --max-num-batched-tokens 8192 \
--enable-chunked-prefill --async-scheduling --performance-mode balanced \
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48]}'
```

- 环境 `TASK_QUEUE_ENABLE=1`（=2 与图互斥）、`OMP_NUM_THREADS=1`。async-scheduling 关闭会退化（rate32 P99 317.6 vs 296.1）。

## Verification

- 原始贡献者实测，开环 `vllm bench serve --dataset-name random --request-rate c --num-prompts 1500 --num-warmups 80`，500in/10out，关键档多次取 worst。
- 相对 TP2 无图基线 rate20：P99 E2E 666.22→266.98ms(-60%)、P99 TPOT 56.09→21.55ms(-62%)。
- 稳定达标最高档 rate26：五次 P99 E2E 291.90/284.11/284.84/276.15/277.67（worst 291.90 < 300），1500/1500 成功，25.93 req/s、total 13222 tok/s；rate28 偶发超线（worst 313.33）、30+ 稳定超线。
- 正确性回归：未改权重精度/未量化，72 个 bench 块输出长度自检 15000/1500=10.0000，best_reproduce 独立复现 PASS，输出与基线一致。

## Limits

- 单并发长输出场景结论反转（TP=2 更优，DP2 第二 die 闲置）；并发形态决定 DP/TP 取舍。
- rate26 SLO 余量仅约 8ms，未做长稳；仅 BF16 + 本版本栈。30+ 需解码层改动（量化/静态 kernel 未验证，参数面已榨干）。
- rate32 单次 296.1 属偶然，近邻 8 采 worst 322.9，不判达标。A2/910B 未验证。