---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-dspine-quantization-flag
title: SGLang DSpine 启动时 --quantization modelslim 传播进 draft 模型，报找不到 modelslim 配置
summary: A3 上 Qwen3.8-27B W8A8 + DSpine 草稿模型启动时，--quantization modelslim 会被传播到 draft 的 ModelConfig，而 draft 目录没有 quant_model_description.json，报 Cannot find the config file for modelslim；删掉该 flag 后由目标模型自动探测即可启动。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [sglang, dspine, modelslim, quantization, draft-model, launcher, w8a8]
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

- 场景：Qwen3.8-27B W8A8 + Qwen3.8-27B-DSpine-b16，A3 TP=4，SGLang main-cann9.2.0-a3。
- 触发条件：启动命令带 `--quantization modelslim`。
- 报错关键字：`Cannot find the config file for modelslim`；服务在加载 draft 模型阶段失败。

## Analysis

- `--quantization modelslim` 是目标模型的量化配置；SGLang 会把它传播到 draft 模型的 ModelConfig。
- DSpine 草稿模型目录没有 `quant_model_description.json`，也不应该按 modelslim 量化方式加载；目标模型本身有量化描述文件，可以由 `_find_quant_modelslim_config` 自动探测。
- 因此显式 flag 在“目标模型量化 + draft 未量化”的组合下反而造成 draft 模型查找失败。

## Change

```bash
# 删除 --quantization modelslim；目标模型让 SGLang 自动探测
--speculative-algorithm DSPINE \
--speculative-draft-model-path <DSPINE_DRAFT_MODEL_PATH> \
--speculative-num-draft-tokens 16
```

## Verification

- 原始贡献者实测，A3 TP=4。
- 改前：带 `--quantization modelslim` 启动，报 `Cannot find the config file for modelslim`，服务未就绪。
- 改后：删除该 flag，目标模型自动探测量化配置，draft 模型正常加载，服务启动并完成压测。
- 正确性：本次未单独做逐字输出对比；服务启动成功，输出与 full 图模式正常。

## Limits

- 仅 SGLang main-cann9.2.0-a3 + Qwen3.8-27B W8A8 + DSpine b16 实测；其他量化方式或 draft 也量化的组合未验证。
- 如果未来版本支持把量化配置限定到 target model，显式 flag 可能重新可用；升级后需回归。
- 该问题与模型权重无关，属于启动参数传播问题。