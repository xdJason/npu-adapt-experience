---
type: Experience
kind: optimization
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-dspine-b16-net-gain
title: Qwen3.8-27B SGLang DSpine b16 在 910C 上 E2E -34.5%、TPOT -42.8%，TTFT +40.8ms
summary: A3 上 Qwen3.8-27B W8A8 + DSpine b16（SGLang main-cann9.2.0-a3，TP4，full 图）在 19K 前缀 + 100 token、100 条串行请求下，TPOT 14.92→8.54ms、E2E 1714.7→1123.8ms，TTFT 237.9→278.7ms；接受长度 4.00，官方五基准 T=0 接受长度基本复现。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [sglang, dspine, speculative-decoding, tpot, e2e, ttft, acceptance-length, full-graph]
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

- 场景：Qwen3.8-27B W8A8 + Qwen3.8-27B-DSpine-b16，A3（Ascend 910C）TP=4，SGLang main-cann9.2.0-a3，full 图模式，CANN 9.2.0。
- 负载：19K token 前缀 + 100 token 输出，temperature=0，10 warmup + 100 条串行；服务 `--mem-fraction-static 0.85`、`--mamba-ssm-dtype bfloat16`、`--speculative-num-draft-tokens 16`。
- 目标：量化 DSpine b16 相对“同模型同参数但关闭投机”的净收益，并确认接受长度。

## Analysis

- DSpine b16 每个 verify 步打包 16 个 draft token；接受长度高时，一步能产出多个 token，TPOT 显著下降。
- 代价是首 token 要等待 verify 步，所以 TTFT 上升约 40.8ms；在长输出、decode 主导的场景，E2E 仍然净赚。
- 接受率随请求单调衰减（约 0.35→0.04），TPOT 呈双峰：接受长度 6~7 时约 2.44ms/tok，接受长度 <3 时约 12~22ms/tok；因此平均值之外还要看分位与业务输出分布。
- full 图是当前唯一可用模式；breakable 分段图会让 DSpine verify 输出全零，见 `sglang-breakable-graph-corrupts-dspine.md`。

## Change

```bash
--speculative-algorithm DSPINE \
--speculative-draft-model-path <DSPINE_DRAFT_MODEL_PATH> \
--speculative-num-draft-tokens 16 \
--mem-fraction-static 0.85 \
--mamba-ssm-dtype bfloat16 \
--cuda-graph-backend-decode full
```

- 生产上保留 full 图；不要使用 breakable。
- 若业务对 TTFT 极敏感（短输入、单轮），需要和 MTP/无投机方案对比；本条目只证明长输出场景的 E2E 净收益。

## Verification

- 原始贡献者实测，A3 TP=4，full 图，19K 前缀 + 100 token，temperature=0，100 条串行。
- 无投机：TTFT mean 237.9ms / TPOT 14.92ms / E2E 1714.7ms（TPOT p90 14.95ms，非常稳定）。
- DSpine b16：TTFT 278.7ms / TPOT 8.54ms / E2E 1123.8ms；TTFT +17.1%（+40.8ms），TPOT −42.8%，E2E −34.5%。
- 接受指标：accept len 4.00、accept rate 0.199、生成吞吐 80.5 tok/s；每请求均值 accept_length 6.34，p50 5.0 / p90 12.5。
- 官方五基准（T=0，全量测试集）接受长度相对 DSpine 模型卡：MT-Bench −1.3%、GSM8K −3.6%、HumanEval −4.2%、MATH-500 −7.9%；MBPP −17.4% 为唯一系统性偏差，怀疑与 w8a8 target 对代码任务的 logit 精度影响有关。
- 正确性：RGDR S=16 与 fp32 对拍 out rel 0.28%，50 步链式递归与老 CI 内核逐点一致（max rel 1.78%）；full 图服务输出正常。T=1 强制采样无法复现，见 Limits。

## Limits

- 仅 SGLang main-cann9.2.0-a3、A3 TP=4、w8a8 target + DSpine b16 实测；官方模型卡是 TP1 bf16，绝对数值不能直接对齐。
- T=1（sampling enabled）无法复现：当前 NPU 投机校验为 greedy-only，`_DFLASH_SAMPLING_VERIFY_AVAILABLE=False`，temperature=1 与 0 输出逐位相同；需要上游补 NPU sampling-verify。
- MBPP 偏差 −17.4% 未完全归因；sanitized 变体排除了数据口径，但仍指向量化 target。
- 不接受 breakable 图模式；该模式下性能指标不可信。
- 该结论只针对长输出/长前缀的串行场景；短输入 TTFT 敏感业务应优先比较 MTP 或无投机。