---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/mtp-gpu-memory-fraction-070
title: Qwen3.8-27B 启用 MTP 时 gpu-memory-utilization 0.80/0.90 会 OOM，降到 0.70 启动
summary: A3 上 Qwen3.8-27B W8A8 TP4 启用 MTP d3 时，0.80/0.90 的显存设置会在 KV 分配阶段失败并出现 Free memory 2.0GiB；把 gpu-memory-utilization 降到 0.70 后 MTP 服务成功启动并完成压测。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [mtp, gpu-memory-utilization, kv-cache, oom, speculative-decoding, launcher, vllm-ascend]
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

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C）TP=4，vLLM 0.32.0 + vllm-ascend 0.32.0rc1。
- 启用 MTP d3（`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`），模型内置 MTP 头。
- 触发条件：`--gpu-memory-utilization` 使用 0.80 或 0.90。服务在启动阶段 KV cache 分配时失败，日志可搜索 `Free memory 2.0GiB`，属于显存不足，不是权重加载错误。

## Analysis

- MTP 激活后，KV cache 的可见显存要同时容纳主模型 KV、draft 工作区和 MTP 的额外 activation profile；相对无 MTP 的配置，显存余量被明显压缩。
- 0.90 是按无 MTP 基线设置的；启用 MTP 后仍按 0.90 申请，会超过实际可用 KV 预算。0.70 是实测可启动且能完成压测的保守值。
- 这不是“每加一个 draft token 就线性多占一份 KV”这么简单；实际还包括 draft 工作区和验证批的 activation。不同 MTP 深度、MNS、TP 都需要重新确认。

## Change

```bash
python -m vllm.entrypoints.cli.main serve <MODEL_PATH> \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.70 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

- 无 MTP 的基线可以继续用 0.90；MTP 场景按 0.70 起测，再用 `npu-smi`/服务日志确认 KV 余量。

## Verification

- 原始贡献者实测，TP4，A3 双卡 4 die；MTP d3。
- 改前：`--gpu-memory-utilization 0.80` 与 `0.90` 均在 KV 分配阶段失败；日志出现 `Free memory 2.0GiB`，服务未启动。
- 改后：`--gpu-memory-utilization 0.70` 成功启动；TP4 MTP d3 的 TTFT 1041.96ms / TPOT 11.57ms / E2E 2183.31ms（14K 输入、conc1、n=20）；TP4 无 MTP 基线为 968.36ms / 16.35ms / 2587.46ms（0.90）。
- MTP d3 的 TPOT 相对无 MTP 下降约 29%，TTFT 上升约 74ms；与 FS1 同开时 TTFT 打平、TPOT 仍下降。
- 正确性：本次未单独做逐字输出对比；MTP 服务启动成功、请求完成，接受长度 >1（启动日志 `Resolved architecture: Qwen3_5MTP`）。

## Limits

- 仅 A3 61GB die、Qwen3.8-27B W8A8、TP4、MTP d3、v0.32.0rc1 实测；TP8、其他 MTP 深度、其他模型需重新确认。
- 0.70 是保守值；在更大显存或更小 MTP 深度下可以上调，但必须同时观察 KV cache 余量与 OOM。
- 本条目只解决 MTP 的显存设置，不解决 capture sizes 问题；后者见 `mtp-capture-sizes-multiple-of-b-times-1-plus-k.md`。