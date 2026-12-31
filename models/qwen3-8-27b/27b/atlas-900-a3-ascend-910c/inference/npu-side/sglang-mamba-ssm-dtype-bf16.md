---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-mamba-ssm-dtype-bf16
title: SGLang 无投机时 mamba-ssm-dtype 回落到 float32，首个请求报 chunk_state dtype 不匹配
summary: A3 上 Qwen3.8-27B DSpine 服务关闭投机后，未显式传 --mamba-ssm-dtype bfloat16 时模型配置中的 float32 会生效，prefill 的 chunk_gated_delta_rule 报 RuntimeError: chunk_state dtype must match initial_state；显式加 bfloat16 后服务正常。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: dtype
status: verified
tags: [sglang, mamba, ssm, bfloat16, gdn, dtype, no-speculative, dspine]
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
- 触发条件：关闭 DSpine 投机（无 spec）启动服务，且没有显式设置 `--mamba-ssm-dtype bfloat16`。
- 报错关键字：`RuntimeError: chunk_state dtype must match initial_state`；服务启动后首个请求在 prefill 的 `chunk_gated_delta_rule` 处崩溃。

## Analysis

- SGLang 的 `_handle_npu_gdn_speculative_ssm_dtype` 只在启用 spec 时自动把 mamba SSM dtype 修正为 bfloat16；关闭投机后，该自动修正不生效。
- 此时 `mamba_ssm_dtype` 回落到模型配置的 float32；NPU GDN 的 chunk prefill 要求 chunk_state 与 initial_state 同为 bfloat16，首个请求即报错。
- 这是无投机路径的 dtype 选择问题，不是权重或模型结构问题；显式传 bfloat16 即可让两条路径一致。

## Change

```bash
# 无投机也显式锁定 bf16
--mamba-ssm-dtype bfloat16
```

- 有投机时 SGLang 会自动设为 bfloat16；显式写出可以避免误传 float32，也便于对照负向测试。

## Verification

- 原始贡献者实测，A3 TP=4，Qwen3.8-27B W8A8。
- 改前：无投机 + 未设 dtype，首个请求报 `RuntimeError: chunk_state dtype must match initial_state`。
- 改后：加 `--mamba-ssm-dtype bfloat16`，无投机服务正常启动并完成 100 条请求；无 spec 基线 TTFT 237.9ms / TPOT 14.92ms / E2E 1714.7ms。
- 正确性：本次未单独做逐字输出对比；服务请求完成，输出正常。

## Limits

- 仅 SGLang main-cann9.2.0-a3 + Qwen3.8-27B + NPU GDN 路径实测；其他模型/其他 ssm dtype 组合需重新验证。
- 如果未来 SGLang 在无投机路径也自动修正 dtype，本条可简化为“不要误传 float32”。
- 该问题不影响启用投机时的默认路径；但显式锁定 bf16 仍是更安全的写法。