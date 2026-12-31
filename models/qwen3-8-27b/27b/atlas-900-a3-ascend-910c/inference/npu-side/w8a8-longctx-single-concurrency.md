---
type: Experience
kind: optimization
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/w8a8-longctx-single-concurrency
title: Qwen3.8-27B 长上下文单并发 bf16→W8A8(ascend) 量化，E2E -27.6~27.9% 且 KV 余量增大
summary: A3 双 die TP=2 上 Qwen3.8-27B 长上下文单并发（10k/20k 输入 × 2k/4k 输出，闭环并发1）换用 ModelScope Eco-Tech/Qwen3.8-27B-w8a8（msmodelslim ascend：act int8 per-token、weight int8 per-channel、KV 不量化），vLLM 自动识别 quantization ascend 并启用 norm_quant/act_quant 融合；四组合 E2E -27.6~27.9%（20000/4000 128.17→92.71s）、TPOT 31.3→22.6ms(-28%)、预填充 6.8k→8.9k tok/s(+30%)、单流解码 32.3→44.8 tok/s(+39%)，权重 55.56→30.37GB、KV 26.84→38.38GiB；只快 28% 而非翻倍因 KV 仍 bf16 加 48/64 层 GDN 递归。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [w8a8, quantization, msmodelslim, ascend, long-context, single-concurrency, gdn, qwen3-8]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392，TP=2）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0 + msmodelslim 26.1.0
updated: 2026-12-30
---

## Context

- Qwen3.8-27B（27.78B dense，64 层 48 GDN+16 full attention）在 A3 双 die TP=2 上做长上下文单并发推理（10k/20k 输入 × 2k/4k 输出）。
- 优化对象是单请求 E2E/TPOT 与显存余量。基线 bf16 原始权重 55.56GB。

## Analysis

- 单并发测的是单请求端到端地板（不受排队影响），反映 prefill 绝对速度 + 单流解码速度。
- W8A8 量化权重与激活（KV 不量化），降低权重搬运并启用 ascend 量化融合；启动日志确认 `Auto-detected quantization method 'ascend'`、`Enabled custom fusions: norm_quant, act_quant`。

## Change

- 换用 W8A8 权重（ModelScope `Eco-Tech/Qwen3.8-27B-w8a8`，msmodelslim ascend 格式，30.37GB/2427 张量），其余拓扑/调度参数与 bf16 完全一致：

```bash
MODELDIR=<W8A8_WEIGHT_DIR> MAXLEN=32768 MODE=fullpiece SIZES="[1,2,4,8]" bash trial.sh
# vllm 自动 --quantization ascend；TP=2 / bt4096 / mns32 / FULL_AND_PIECEWISE[1,2,4,8] / async-scheduling / chunked-prefill
```

## Verification

- 原始贡献者实测，单并发闭环 `--max-concurrency 1`、每组合 n=3 串行、`--ignore-eos`、输出长度 8 轮全核验（Total generated tokens == 3×OUT）。
- 四组合 E2E -27.6~27.9%（20000/4000：128.17→92.71s）；TPOT 31.3→22.6ms(-28%)；TTFT -23~24.5%；预填充 6.8k→8.9k tok/s(+30%)；单流解码 32.3→44.8 tok/s(+39%)；KV 26.84→38.38GiB。
- 正确性回归：输出长度自检全过；README 记录 smoke 输出与 bf16 逐字一致 + 模型卡 GPQA-D 90.91 vs 浮点 89.2（结论性记录，原始 smoke 输出未本地归档）。

## Limits

- 只快 28% 而非翻倍：KV 仍 bf16 + 48/64 层 GDN 递归状态更新非纯权重带宽受限（推断性分析）。
- 收益仅单并发长上下文口径，高并发吞吐未测。
- 权重完整性：仓库 crc32.txt 过期，改用结构校验（safetensors 头部 vs 文件长度、index 覆盖 2427 张量、远程 Content-Length 三重）。