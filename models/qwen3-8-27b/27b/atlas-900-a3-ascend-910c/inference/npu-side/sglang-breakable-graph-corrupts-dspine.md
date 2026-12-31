---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-breakable-graph-corrupts-dspine
title: SGLang DSpine b16 用 breakable 图模式输出全零，必须回退 full 图
summary: A3 上 DSpine b16 + --cuda-graph-backend-decode breakable 能启动并捕获 verify 图，但 64-token 冒烟全部输出 0、spec_accept_length 虚高 12.8；切回 full 图后同一栈输出正常，属于 breakable runner 与 hybrid 状态传递的上游兼容性缺陷。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [sglang, dspine, breakable, piecewise, cudagraph, output-zero, hybrid-attention, mamba]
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

- 场景：Qwen3.8-27B W8A8 + DSpine b16，A3 TP=4，SGLang main-cann9.2.0-a3。
- 触发条件：启用 `--cuda-graph-backend-decode breakable`（piecewise 分段图）。
- 现象：服务 health=200，verify 图捕获成功（`num_tokens_per_req=16`），但 64-token 冒烟全部输出 0（`!!!!!!`），16-token 冒烟同样损坏；spec 指标显示 `spec_accept_length 12.8`，属于“接受垃圾”的空转。

## Analysis

- breakable 分段图在 DSpine verify（bs×16 + mamba/RGDR 滚动状态）下，分段捕获/重放没有正确传递 hybrid linear attention 的状态，导致 target verify 的 logits/token 选择损坏。
- full 图模式使用同一补丁栈、同一模型，输出正常；因此问题定位在 breakable runner + HybridLinearAttnBackend 的状态管理，与 RGDR S=16 补丁栈无关。
- 高 spec_accept_length 是无效指标：draft 和 target 都输出了错误结果，接受计数不能代表正确性，必须看输出文本。

## Change

- 回退 full 图模式，不使用 breakable：

```bash
# 可用
--cuda-graph-backend-decode full

# 不可用（会输出全零）
# --cuda-graph-backend-decode breakable
```

- 在 breakable 修复前，把 full 图作为 DSpine b16 的唯一生产模式；排查此类问题时，先做输出文本检查，再看 spec 指标。

## Verification

- 原始贡献者实测，A3 TP=4，DSpine b16。
- breakable：服务启动并捕获 verify 图；64-token 冒烟输出全 0，16-token 冒烟同样损坏；`spec_accept_length 12.8` 但 token 选择错误。
- full：同栈输出正常；100 条请求完成（TTFT 278.7ms / TPOT 8.54ms / E2E 1123.8ms）。
- 诊断对照：full 与 breakable 使用同一 RGDR 补丁栈，只有 decode 图模式不同，故问题归因于 breakable 路径。

## Limits

- 仅 DSpine b16 / SGLang main-cann9.2.0-a3 实测；其他投机方案（DFlash2、MTP）的 breakable 行为可能不同。
- 这是上游 functional bug，本条目只给出规避；不能通过调参数修复 full/breakable 的状态传递。
- breakable 下的性能指标不可信，不能用来比较 TTFT/TPOT。