---
type: Experience
kind: fix
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/gdn-mamba-forces-chunked-prefill
title: Qwen3.5-4B GDN/mamba 状态强制依赖 chunked prefill，关闭触发 align 断言启动失败
summary: A3 上 Qwen3.5-4B（GDN 混合注意力）试图关闭 chunked prefill 以分离 prefill/decode 步时启动失败 Assertion failed Chunked prefill is required for mamba cache mode 'align'；GDN/mamba 状态在 vLLM 里强制依赖 chunked prefill，prefill/decode 分步这条路在框架层被堵死，须保留 --enable-chunked-prefill，混合步尾延迟改用图捕获手段解决。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [gdn, mamba, chunked-prefill, assertion, hybrid-attention, vllm-ascend, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.0"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0rc2 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3.5-4B（混合注意力 + Mamba/GDN）在 A3 上以 vLLM 推理，混合负载下 decode TPOT 被 prefill 干扰抬高。
- 触发条件：尝试关闭 chunked prefill（想让 prefill/decode 分步以削平 ITL 尖峰）。启动即失败，可搜索报错：`Chunked prefill is required for mamba cache mode 'align'`。

## Analysis

- GDN/mamba 的递归状态在 vLLM 里强制依赖 chunked prefill（mamba cache mode 'align'），框架显式断言禁止关闭。
- 因此“prefill/decode 分步”这条优化路径在框架层被堵死，不是参数可调。

## Change

- 保留 `--enable-chunked-prefill`，不尝试关闭。
- 混合步尾延迟改用图捕获手段（FULL_AND_PIECEWISE + splitting_ops）解决，见 `mixed-step-piecewise-cudagraph-73ms-spike.md`。

## Verification

- 原始贡献者实测。关闭 chunked prefill 必现 align 断言启动失败；保留后服务正常启动并跑通压测。
- 正确性：未改权重精度。

## Limits

- 约束为框架显式校验，新版本可能变化；仅 vllm-ascend 0.30.0rc2 + A3 实测。
- 本条只说明该路径不可行；混合步尾延迟的有效解法是图捕获（另条）。