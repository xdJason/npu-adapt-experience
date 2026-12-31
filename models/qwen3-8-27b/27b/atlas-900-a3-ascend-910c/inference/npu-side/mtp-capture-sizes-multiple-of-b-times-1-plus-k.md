---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/mtp-capture-sizes-multiple-of-b-times-1-plus-k
title: Qwen3.8-27B MTP 的 cudagraph_capture_sizes 必须按 B×(1+K) 且不超过 max
summary: A3 上 Qwen3.8-27B TP4 启用 MTP + FS1 时，capture sizes 若不是 (1+K) 的倍数或超过 max，启动会报 No valid cudagraph sizes；按 TP4 K=3 配 [4,8,12,16]、TP8 K=4 配 [5,10] 后可启动并跑通。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [mtp, cudagraph, capture-sizes, flashcomm1, launcher, vllm-ascend, tp4]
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

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C），TP=4/TP=8，vLLM 0.32.0 + vllm-ascend 0.32.0rc1。
- 启用 MTP（d3/d4）并配合 `FULL_DECODE_ONLY`；部分实验同时启用 FlashComm1。
- 触发条件：手工给 `cudagraph_capture_sizes` 传入不满足对齐条件的列表。服务启动阶段报 `No valid cudagraph sizes`，或出现 capture size 校验断言。

## Analysis

- MTP 的每个 verify 步会同时验证 `1+K` 个 token（1 个主 token + K 个 draft token）。vllm-ascend 的捕获档位校验要求 capture size 是 `(1+K)` 的倍数，并且不超过最大并发对应的 `max`。
- 启用 FlashComm1 时，SP 模式还要求 capture size 是 `tp_size` 的倍数；两者叠加需要 `(1+K)` 与 `tp` 的最小公倍数对齐。TP4 + MTP d3 时 `K+1=4`，正好等于 TP，所以 `[4,8,12,16]` 可用；TP8 + MTP d4 时 `K+1=5`，用 `[5,10]`。
- 不配置 `cudagraph_capture_sizes` 时，vllm-ascend 会按默认规则推导；在需要显式控制档位的场景，必须自己算对齐，不能直接照搬无投机时的 `[1,2,4,8]`。

## Change

- 显式配置时按 `size = B × (1+K)` 生成，取 `(1+K)` 与 `tp_size` 的公倍数，且不超过 `max_num_seqs × (1+K)`。

```bash
# TP4 + MTP d3 + FS1
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,12,16]}' \
--speculative-config '{"method":"mtp","num_speculative_tokens":3}'

# TP8 + MTP d4
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[5,10]}' \
--speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

## Verification

- 原始贡献者实测，v0.32.0rc1，TP4/TP8。
- TP4 + MTP d3：`K+1=4`，capture sizes `[4,8,12,16]`，启动成功；TPOT 11.57ms、E2E 2183.31ms（14K、conc1、n=20）。
- TP4 + FS1 + MTP d3：`K+1=4` 与 tp=4 对齐，TTFT 978.68ms、TPOT 12.03ms、E2E 2167.51ms，FS1 生效。
- TP8 + MTP d4：`K+1=5`，capture sizes `[5,10]`，TPOT 10.62ms、E2E 1860.29ms，acceptance length 2.42。
- 未配对齐列表时：启动报 `No valid cudagraph sizes` 或 capture 校验断言（贡献者记录）；按上述列表后不再出现。
- 正确性：本次未单独做逐字输出对比；服务启动与压测完成，MTP 接受长度 >1。

## Limits

- 仅 v0.32.0rc1、A3、TP4/TP8、MTP d3/d4 实测；其他版本/TP/K 组合需重新计算公式。
- v0.34.0rc1-a3 上显式 `cudagraph_capture_sizes` 反而会触发 ERR99999（见 `explicit-capture-sizes-err99999.md`）；升级版本时必须回归“是否允许显式列表”。
- 该对齐规则只解决启动与捕获档位，不解决显存；显存见 `mtp-gpu-memory-fraction-070.md`。