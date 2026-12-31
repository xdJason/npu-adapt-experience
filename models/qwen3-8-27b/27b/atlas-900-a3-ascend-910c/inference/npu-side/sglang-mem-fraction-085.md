---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-mem-fraction-085
title: SGLang DSpine b16 的 mem-fraction-static 0.90 在 19K prefill OOM，降到 0.85
summary: A3 上 Qwen3.8-27B W8A8 + DSpine b16 以 --mem-fraction-static 0.90 启动，19K 前缀 eager prefill 时 MoE down_proj 分配 162MiB 失败、free 仅 134MiB；DSpine 的 mamba 状态池约为 DFlash2 的两倍，降到 0.85 后服务可完成压测。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [sglang, dspine, mem-fraction-static, oom, prefill, mamba-state, launcher]
stack_npu: Atlas 900 A3 / Ascend 910C 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: "9.2.0"
stack_driver: unknown
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: SGLang main-cann9.2.0-a3 + sgl-kernel-npu (DSpine PR 60888)
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8 + DSpine b16，A3 TP=4，SGLang main-cann9.2.0-a3，full 图模式。
- 负载：19K token 前缀 + 100 token 输出；启动参数 `--mem-fraction-static 0.90`。
- 报错关键字：prefill 时 MoE down_proj 分配约 162MiB 失败，日志 free 仅约 134MiB；服务在长前缀请求时 OOM。

## Analysis

- DSpine b16 的 mamba 状态池比 DFlash2 大一倍，启动后占用更多静态显存；0.90 的 mem fraction 留给 prefill activation 的余量不足。
- 这不是“模型权重放不下”，而是启动时把显存预算抬得过高，导致运行时的大 batch prefill 无空间分配。
- 把 mem fraction 降到 0.85 可以给 prefill 留出余量，同时仍能容纳 DSpine 状态池和 KV cache。

## Change

```bash
--mem-fraction-static 0.85
```

- 保持 `--speculative-num-draft-tokens 16`、full 图模式、`--mamba-ssm-dtype bfloat16`。
- 如果仍出现 OOM，再按实际并发和前缀长度继续下调，或用 `--max-running-requests` 限制并发；不要只加 mem fraction。

## Verification

- 原始贡献者实测，A3 TP=4，Qwen3.8-27B W8A8 + DSpine b16。
- 改前：`--mem-fraction-static 0.90`，19K 前缀 eager prefill 时 MoE down_proj 分配 162MiB 失败，free 仅 134MiB，服务不可用。
- 改后：`--mem-fraction-static 0.85`，服务启动并完成 100 条请求（19K 前缀 + 100 token，temp=0）；TTFT 278.7ms / TPOT 8.54ms / E2E 1123.8ms。
- 正确性：本次未单独做逐字输出对比；服务请求完成，输出正常。

## Limits

- 仅 SGLang main-cann9.2.0-a3、A3 TP=4、DSpine b16、19K 前缀实测；其他上下文长度/并发需重新确认。
- 0.85 是容量与余量的折中，不代表更大上下文/更高并发也安全。
- 无投机基线可以用更低的 mem fraction；不要用无投机配置的数值直接套到 DSpine。