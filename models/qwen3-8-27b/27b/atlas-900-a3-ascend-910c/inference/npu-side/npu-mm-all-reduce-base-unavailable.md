---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/npu-mm-all-reduce-base-unavailable
title: Qwen3.8-27B 910C 上 npu_mm_all_reduce_base 在 CANN 9.2.1 三种 comm_mode 下均不可用
summary: A3（Ascend910_9382）上 TP4 调 torch_npu.npu_mm_all_reduce_base，comm_mode 的 aiv、ai_cpu 与默认 nullptr 分别在 A2 限制、SoC version ascend910_93 未注册处失败；RS 版 npu_mm_reduce_scatter_base 已注册并可用，因此改用 RS 融合或 RS+AG。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [mc2, all-reduce, reduce-scatter, comm-mode, cann, ascend910-93, torch-npu, operator-availability]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.5.0"
stack_torch: "2.10.0"
stack_torch_npu: "2.10.0.post7"
stack_framework: vLLM 0.32.0 + vllm-ascend 0.32.0rc1
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C / Ascend910_9382）TP=4，CANN 9.2.1，torch_npu 2.10.0.post7。
- 目标：评估 MC2 的 Matmul+AllReduce 融合，调用 `torch_npu.npu_mm_all_reduce_base`，使用正确的 schema 与 4-rank TP4。
- 触发条件：尝试 `comm_mode` 的 `aiv`、`ai_cpu`、默认 `nullptr` 三种取值。

## Analysis

- `aiv`：报错 `AclNN_Parameter_Error(EZ1001): For A2, commMode only support nullptr or 'ai_cpu', but it is 'aiv'`，说明 aiv 实现是 A2 SoC 专属。
- `ai_cpu` 与默认 `nullptr`：报错 `Config_Error: SoC version ascend910_93 verification failed. This SoC is not configured through the AddConfig API of the OpDef class`，说明 CANN 9.2.1 没有为 910_93 注册该实现。
- 平台不对称：同版本的 `npu_mm_reduce_scatter_base`（RS 版）已为 910_93 注册，且 MMRS 集成实验的 512/1024 层挂接成功；AR 类 MC2 内核未随 CANN 9.2.1 A3 版发布。
- 这不是 TP 数、rank 数或输入 shape 问题；2-rank 冒烟即可复现 `SoC verification failed`。dequant_scale 的 `[1,N]`/`[N]` 也会在分发处被拒，说明问题在 OpDef 注册而不是包装层。

## Change

- 不启用 `npu_mm_all_reduce_base` / AR 类 MC2。
- 需要通信融合时，改用已注册的 RS 版 `npu_mm_reduce_scatter_base`（prefill-only，见 `mmrs-prefill-fusion.md`）；否则走普通 RS+AG。

```bash
# 不可用：npu_mm_all_reduce_base
# 可用：npu_mm_reduce_scatter_base（MMRS）
# 或者回退到普通 all_reduce/RS+AG
```

## Verification

- 原始贡献者实测，4-rank TP4，正确 schema：
  - `comm_mode="aiv"` → `AclNN_Parameter_Error(EZ1001)`，A2 专属限制。
  - `comm_mode="ai_cpu"` → `SoC version ascend910_93 verification failed`。
  - `comm_mode=nullptr` → 同样 `SoC version ascend910_93 verification failed`。
- 2-rank 冒烟同样复现；说明与 rank 数无关。
- 同版本 `npu_mm_reduce_scatter_base` 可用于 910_93；MMRS 集成实验 512/1024 层挂接成功。
- 正确性：该条目是可用性/注册问题，未运行成功路径的输出对齐；RS 路径的正确性由 `mmrs-prefill-fusion.md` 的贪心输出一致与算子微基准覆盖。

## Limits

- 仅 CANN 9.2.1 + Ascend910_9382（A3）实测；其他 CANN/SoC 版本可能已注册，需重新验证。
- 本条不提供 AR 类 MC2 的替代实现；自研 AIV 通算核未验证。
- 若要隐藏 AR 通信，当前可行的是计算-通信重叠调度，不是 AR 类 MC2。