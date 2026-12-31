---
type: Experience
kind: fix
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/ee1023-graph-capture-stream-quota
title: Qwen3-4B A3 双 die 默认 19 档 cudagraph 捕获触发 EE1023 流资源耗尽，精简到 9 档启动
summary: A3 单卡双 die 上 Qwen3-4B 启用 ACL Graph 用默认 19 档 cudagraph_capture_sizes 启动即崩 EE1023 Alloc Stream resource failed Too many streams are created（rtStreamBeginCapture execution failed），TP2/DP2、gmu0.60 均复现且与显存余量无关；torch_npu 最小探针每 die 捕获一个 matmul 成功证明硬件具备捕获能力，故障在全引擎流总量超单 die 配额；显式精简到 9 档 [1,2,4,8,12,16,24,32,48] 后 Graph capturing finished in 3 secs took 0.47 GiB 服务正常启动。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [ee1023, cudagraph, capture-sizes, stream-resource, acl-graph, vllm-ascend, qwen3]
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

- Qwen3-4B（dense GQA，BF16 未量化）在 A3 单卡双 die 上以 vllm-ascend 0.30.0 正式版 + CANN 9.2.1 起推理服务，启用 ACL Graph 捕获。
- 触发条件：使用默认 19 档 `cudagraph_capture_sizes`。启动即崩，可直接搜索的报错关键字：`EE1023`、`Alloc Stream resource failed`、`Too many streams are created`、`rtStreamBeginCapture execution failed`。
- TP=2 / DP=2、gmu 0.60 均复现（消融 P1/P2/P11/P19/P20），与显存余量无关。

## Analysis

- 每档捕获各新建 capture stream，全引擎流总量超单 die 配额 → 资源分配失败。
- 已排除硬件/驱动不具备捕获能力：torch_npu 最小探针（不依赖 vllm，每 die 用 `torch.npu.NPUGraph()` 捕获一个 64x64 matmul）两 die 均 capture OK。故障定位在 vllm-ascend 全引擎流资源总量，而非单算子捕获能力。
- 已排除显存不足：gmu 0.60 仍崩，现象与显存余量无关。

## Change

- 显式给精简的 9 档捕获尺寸（与 FULL_AND_PIECEWISE 配合）：

```bash
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48]}'
```

- 取舍：12 档（扩到 160）无收益且高 rate 有请求未完成；19 档必崩。9 档是本环境实测可用上限附近的精简集。

## Verification

- 原始贡献者实测。改前默认 19 档启动即崩（必现）；改后 9 档日志 `Graph capturing finished in 3 secs, took 0.47 GiB`，服务正常启动并跑完全部压测。
- 同口径消融（开环 500in/10out、num-prompts 1500、warmup 80、单次）：DP2 无图 rate32 P99 E2E 529.5ms → DP2+图9 296.1ms、P99 TPOT 44.3→25.9ms（图捕获收益详见同目录 optimization 经验）。
- 正确性：未改权重精度，72 个 bench 块输出长度自检 15000/1500=10.0000，输出与基线一致。

## Limits

- 仅验证 A3/Ascend910_9392 + vllm-ascend 0.30.0 + CANN 9.2.1，max-num-seqs 128、批 ≤48。更大模型/更高并发可能再触配额，加档必须实测。
- A2/910B 未验证。9 档是环境特化精简集，非普适最优；换硬件/版本需重新标定流配额。
- 与 Qwen3-8B 的 EE1023 解法不同（8B 用 FULL_DECODE_ONLY），属模型形状/capture 规模相关，见 `../../../../qwen3-8b/8b/atlas-900-a3-ascend-910c/inference/npu-side/ee1023-full-decode-only-dual-die.md`。