---
type: Experience
kind: fix
id: qwen3-8b/8b/atlas-900-a3-ascend-910c/inference/npu-side/gmu090-mml8192-capture-oom
title: Qwen3-8B gmu0.90 加 max-model-len8192 致 cudagraph 捕获期 Failed to apply for memory，降 0.85 加 4096
summary: A3 双 die 上 Qwen3-8B 设 gpu-memory-utilization=0.90 加 max-model-len=8192 时 KV 预留 46.5+GiB，cudagraph 捕获期无 headroom 必现 Failed to apply for memory 启动失败；逐档下调 gmu 单变量定位 0.85 为可用上限，改 gmu0.85 加 max-model-len4096 后启动通过 KV 容量 626816 token（约 43GiB），业务 500in/10out 实际在途约 2 条远未触顶，全部压测 0 失败。
model: qwen3-8b
version: 8b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [gpu-memory-utilization, max-model-len, kv-cache, capture-oom, cudagraph, vllm-ascend, qwen3]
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

- Qwen3-8B（bf16）在 A3 单卡双 die TP=2 上起 vllm-ascend 0.30.0 推理服务并启用 cudagraph 捕获。
- 触发条件：`--gpu-memory-utilization 0.90` 叠加 `--max-model-len 8192`。捕获期必现 `Failed to apply for memory`，服务起不来。

## Analysis

- gmu0.90 + MML8192 时 KV cache 预留 46.5+GiB，cudagraph 捕获阶段需要额外 headroom，显存被 KV 占满后捕获分配失败。
- 逐档下调 gmu 单变量定位：0.85 是该 die 显存下的可用上限。MML 从 8192 降到 4096 进一步缩小 KV 占用（业务输入 500/输出 10，4096 足够）。

## Change

```bash
--gpu-memory-utilization 0.85 --max-model-len 4096
```

- 取舍：0.85 是经验上限而非普适值；长上下文业务需重新标定 gmu 与 MML。

## Verification

- 原始贡献者实测。改前 gmu0.90+MML8192 捕获期必现 Failed to apply for memory；改后启动通过，KV 容量 626816 token（约 43GiB），实际在途仅约 2 条远未触顶。
- 正确性：bf16 不变量未改，全部压测 1500/0 失败。

## Limits

- 仅验证短上下文（500in/10out）；长上下文需重新标定，0.85 非普适。
- 与 EE1023 流配额崩溃独立（本条是显存 headroom，那条是 stream 数量），见 `ee1023-full-decode-only-dual-die.md`。
- A2/910B 未验证。