---
type: Experience
kind: optimization
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/mmrs-prefill-fusion
title: Qwen3.8-27B MM+ReduceScatter prefill 融合仅降 TTFT 0.7~1.0%，decode 融合 TPOT 恶化 573%
summary: A3 上 Qwen3.8-27B W8A8 TP4 启用 npu_mm_reduce_scatter_base 的 prefill-only 融合，conc1 TTFT 降 6.7~9.6ms、贪心输出一致，但 decode 路径融合会让 TPOT 从约 16ms 升到 108ms；因此只保留 prefill 融合，decode 保持 RS+AG。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [mmrs, reduce-scatter, communication-fusion, prefill, decode, tp4, vllm-ascend]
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
- 测试对象：`npu_mm_reduce_scatter_base` 的量化 MM+ReduceScatter 融合，分别只挂 prefill 路径与同时挂 decode 路径。
- 负载：14K 输入 / 100 token 输出，conc1 与 conc10；对比基线（融合关）、prefill-only 融合、prefill+decode 融合。

## Analysis

- prefill 路径的通信暴露占比本来就只有约 20ms 量级，且本模型 conc1 的 TTFT 主要由 prefill 计算决定；MMRS 融合能隐藏一部分通信，但上限有限，实测只有 6.7~9.6ms。
- decode 路径是 host-dispatch 主导：每层都要发自定义融合 op + RS + AG，host 开销吃穿 17.8ms 的步预算，导致 TPOT 从约 16ms 恶化到 108ms；这不是“融合没生效”，而是融合本身不适合该 decode 形态。
- 因此正确做法是 prefill-only 门控：prefill 保留融合，decode 回退 RS+AG。这样能拿到小幅 TTFT 收益，同时不破坏 TPOT。

## Change

- 在 linear op 中只对 prefill 路径挂接 `npu_mm_reduce_scatter_base`；decode 路径显式回退 RS+AG。
- 不要开启 decode 融合；也不要同时开启 AIV 全局模式来“补”decode，实测同样恶化。

```bash
# 伪代码：仅在 prefill 路径启用 MMRS
if is_prefill:
    out = npu_mm_reduce_scatter_base(x, weight, hcom, ...)
else:
    out = all_reduce(npu_mm(x, weight), hcom)
```

## Verification

- 原始贡献者实测，TP4，A3；算子微基准与端到端 A/B 均做过。
- conc1：融合关 TTFT 965.97ms；prefill-only 959.24ms（−6.7ms，−0.7%）；另一轮 A/B 为 955.46ms（−9.59ms）。TPOT 约 16.15ms，基本不变；512 个挂接点全部 wired，融合失败 0 次。
- conc10：融合关 TTFT 7952.79ms；prefill-only 7937.84ms（−14.95ms，−0.19%）；TPOT 不变。
- 错误路径：prefill+decode 融合在 conc1 的 TPOT 108.48ms（+573%），conc10 TTFT 18504.95ms（+132%）、P90 +195%；AIV 全局模式 TPOT 114~145ms，同样不可用。
- 正确性：贪心解码输出一致；decode 路径的 TPOT 无扰动（prefill-only 门控生效）；算子微基准正确性门通过。
- 结论：prefill 融合是“免费但微小”的叠加项，收益上限约 10~20ms；decode 融合禁用。

## Limits

- 仅 Qwen3.8-27B W8A8、910C TP4、vLLM 0.32.0rc1 实测；其他 TP/模型/并发需要重新验证。
- 本实现是自定义补丁，不是上游默认能力；升级 vllm-ascend 后需要重新对照 API 与融合路径。
- 该融合不能把 14K TTFT 从约 965ms 压到 400ms；剩余时间主要在 prefill 计算，不在通信。
- 不要把其他模型/其他并发口径下的“TTFT −89.8%”套用到本场景；那是 100×10 并发队列口径，不是 conc1 单请求。