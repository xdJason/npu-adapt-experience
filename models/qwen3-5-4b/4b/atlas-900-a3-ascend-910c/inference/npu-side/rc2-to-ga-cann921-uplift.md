---
type: Experience
kind: optimization
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/rc2-to-ga-cann921-uplift
title: Qwen3.5-4B 同机同配置只换镜像 vllm-ascend rc2→0.30.0 正式版加 CANN 9.2.1，P99 E2E -9%
summary: A3 上 Qwen3.5-4B 同一台机器同一份配置只换镜像（vllm-ascend 0.30.0rc2+CANN9.2.0/driver25.2.1 → 0.30.0 正式版+CANN9.2.1/driver25.5.0，torch/torch_npu/vllm 完全相同）的干净对照：rate10 P99 E2E 318.3/317.5/320.1→294.4/289.5/285.9ms(-9.0%)、Mean 193.8→175.6ms(-9.4%)，但 P99 ITL 46.9→49.9~51.4ms(+7% 变差)，说明新版优化点在 decode 流量对 prefill 的干扰而非单步 decode 速度。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: environment
status: verified
tags: [version-uplift, cann, vllm-ascend, controlled-experiment, tail-latency, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.0 → 9.2.1"
stack_driver: "25.2.1 → 25.5.0"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0rc2 → 0.30.0 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3.5-4B 在 A3 双 die 上在线服务，500in/10out 开环。对照机同硬件比本机快 6~9%，微基准已证硬件无差异，嫌疑集中软件版本。
- 优化对象是 P99 E2E。两栈只差两处：vllm-ascend rc2→正式版、CANN 9.2.0→9.2.1（driver 25.2.1→25.5.0）；torch/torch_npu/triton/vllm 完全相同。

## Analysis

- 干净对照实验：同一台机器、同一份配置，只换镜像，其它一切不变 → 排除硬件与配置差异，收益归因软件版本。
- 反常点：P99 ITL 反而变差（46.9→50.2）但 E2E 大幅改善 → 新版优化点在“decode 流量对 prefill 的干扰”，而非单步 decode 速度。

## Change

- 升级镜像：vllm-ascend 0.30.0rc2 → 0.30.0 正式版，CANN 9.2.0 → 9.2.1（driver 25.2.1 → 25.5.0）。配置不变。

## Verification

- 原始贡献者实测，rate10、n=800、warmup80、三次。
- P99 E2E：rc2+CANN9.2.0 318.3/317.5/320.1 → 0.30.0+CANN9.2.1 294.4/289.5/285.9ms(-9.0%)；Mean E2E 193.8→175.6(-9.4%)；P99 TTFT 121.9→114~121(-4%)。
- P99 ITL 46.9→49.9~51.4(+7%，变差，须如实标注)。
- 正确性回归：权重与 tokenizer 未改；功能回归以同配置服务正常产出声明（未做独立任务级精度评测）。

## Limits

- vllm-ascend 与 CANN 两组件同换，无法归因单一组件贡献。
- P99 ITL 回归 +7%；对单步 decode 延迟敏感的场景需权衡。
- 仅 A3/Ascend910_9392 实测；收益依赖具体版本组合。