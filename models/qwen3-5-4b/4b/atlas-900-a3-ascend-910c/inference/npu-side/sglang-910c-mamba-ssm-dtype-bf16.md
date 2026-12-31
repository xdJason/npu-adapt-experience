---
type: Experience
kind: fix
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-910c-mamba-ssm-dtype-bf16
title: Qwen3.5-4B SGLang 在 910C 启动崩溃 FP32 initial_state only supported on Ascend950，改 mamba-ssm-dtype bfloat16
summary: A3/910C 上用 SGLang 起 Qwen3.5-4B（GDN 混合）默认启动崩溃 RuntimeError FP32 initial_state is only supported on Ascend950 (arch35)，因其 GDN 路径未适配 910C；加 --mamba-ssm-dtype bfloat16 后才能启动，但目标负载 500in/10out 下 SGLang 各方面均劣于 vllm-ascend（rate16 E2E 1171 vs 905ms、TTFT 1.9x），本条只解决启动阻塞，引擎选型仍推荐 vllm-ascend。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [sglang, mamba-ssm-dtype, gdn, arch35, startup-crash, ascend-910c, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.5.0"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: sglang 0.5.23.dev1021（ascend sglang 镜像）
updated: 2026-12-30
---

## Context

- 在 A3/910C 上评估用 SGLang 起 Qwen3.5-4B（GDN 混合注意力）做推理。
- 触发条件：SGLang 默认启动。崩溃，可搜索报错：`FP32 initial_state is only supported on Ascend950 (arch35)`。

## Analysis

- SGLang 的 GDN/mamba 路径默认 initial_state 用 FP32，仅适配 Ascend950（arch35），未适配 910C → 启动崩溃。
- 加 `--mamba-ssm-dtype bfloat16` 把 SSM 状态改 bf16 后可在 910C 启动。

## Change

```bash
--mamba-ssm-dtype bfloat16
```

## Verification

- 原始贡献者实测。改前默认启动崩溃（必现）；改后服务启动成功并完成 500in/10out 压测。
- 正确性：未改权重；本条只解决启动阻塞。

## Limits

- 仅解决启动；SGLang 在 A3 上整体劣于 vllm-ascend（rate8 E2E 1051 vs 622ms、rate16 1171 vs 905ms，纯 prefill 饱和 14.6k vs 17.7k tok/s），引擎选型不推荐 SGLang。
- 仅 sglang 0.5.23.dev1021 + 910C 实测；新版若适配 910C 的 FP32 路径结论可能失效。