---
type: Experience
kind: fix
id: qwen3-8b/8b/atlas-900-a3-ascend-910c/inference/npu-side/ee1023-full-decode-only-dual-die
title: Qwen3-8B A3 双 die TP=2 默认 FULL_AND_PIECEWISE 11 档捕获触发 EE1023，改 FULL_DECODE_ONLY 启动
summary: A3 单卡双 die TP=2 上 Qwen3-8B 用默认 cudagraph_mode=FULL_AND_PIECEWISE 的 11 个 capture size 启动即崩 EE1023 Too many streams are created / rtStreamBeginCapture resource alloc fail；改 FULL_DECODE_ONLY 后稳定启动 80~100s 就绪后续 1500 请求 0 失败，FULL 虽可启动但 rate7 P99 313.17 vs FULL_DECODE_ONLY 305.53 无收益；与 Qwen3-4B/3.5-4B 必须 FULL_AND_PIECEWISE 的结论相反，属模型形状与 capture 规模相关。
model: qwen3-8b
version: 8b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [ee1023, cudagraph, full-decode-only, stream-resource, tp2, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392，TP=2）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0
updated: 2026-12-30
---

## Context

- Qwen3-8B（dense GQA，36 层，bf16，约 16GB）在 A3 单卡双 die、TP=2 上以 vllm-ascend 0.30.0 正式版 + CANN 9.2.1 起推理服务。
- 触发条件：默认 `cudagraph_mode=FULL_AND_PIECEWISE`（11 个 capture size）。启动即崩，可搜索报错：`EE1023`、`Too many streams are created`、`rtStreamBeginCapture ... resource alloc fail`。

## Analysis

- 11 档捕获在 A3 双 die TP=2 上耗尽 stream 资源，捕获阶段资源分配失败。
- 降级路径单变量验证：FULL_AND_PIECEWISE（崩）→ FULL（可启动）→ FULL_DECODE_ONLY（可启动）。FULL 与 FULL_DECODE_ONLY 都能起，但 FULL 在 rate7 P99 313.17ms vs FULL_DECODE_ONLY 305.53ms（差 2.5%，无收益），故选 FULL_DECODE_ONLY。
- 与 Qwen3-4B/3.5-4B 结论相反：4B 系必须 FULL_AND_PIECEWISE 才能让混合步进图（见 `../../../../qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/ee1023-graph-capture-stream-quota.md`）。差异源于模型形状/capture 规模与并行拓扑，不能跨模型照搬模式。

## Change

```bash
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

- 注意：JSON 经 `--compilation-config` 传入，不要用 `-O` 传 JSON。其余参数 gmu0.85 / MML4096 / MNS64 / MNBT16384 / --no-enable-prefix-caching。

## Verification

- 原始贡献者实测。改前默认 FULL_AND_PIECEWISE 启动即崩（必现）；改后 FULL_DECODE_ONLY 稳定启动 80~100s 就绪（权重加载 + torch.compile 18.9s + 捕获），后续全部压测 1500 请求 0 失败。
- 正确性：bf16 精度不变量未改，全部 run 1500/0 失败；未做任务级精度评测（功能回归以 0 失败 + 精度无变更声明）。

## Limits

- 绑定 vllm-ascend 0.30.0 + CANN 9.2.1 + A3 双 die TP=2；未来版本若修复 piecewise 流资源需重评。
- 本条只解决启动崩溃；DP=2 vs TP=2 的吞吐优化是另一决策（本模型最优为 DP=2/TP=1，但完整启动命令与原始日志暂缺，未单独成条）。
- A2/910B 未验证。