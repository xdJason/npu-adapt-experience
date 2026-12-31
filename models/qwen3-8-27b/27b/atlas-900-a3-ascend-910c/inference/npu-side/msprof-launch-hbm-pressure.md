---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/msprof-launch-hbm-pressure
title: msprof launch 模式每 die 常驻约 47GB HBM，与 vLLM KV 冲突，改用 torch profiler 运行时挂接
summary: A3 上对 Qwen3.8-27B TP4 服务做算子级 profiling 时，msprof launch 模式在 64GB die 上常驻约 47GB，导致 WorkerProc 报 Free memory 13.74/61.28 并初始化失败；改用 torch profiler 的 /start_profile 与 /stop_profile 后成功采到 4 rank 数据。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: environment
status: verified
tags: [msprof, profiling, torch-profiler, hbm, launch-mode, vllm, tp4, environment]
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

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C）TP=4，vLLM 0.32.0 + vllm-ascend 0.32.0rc1；目标是对 14K prefill 做算子级 profiling。
- 触发条件：使用 msprof launch 模式包住 vLLM 服务，同时服务 `--gpu-memory-utilization 0.90`。
- 报错关键字：WorkerProc 初始化失败，日志 `Free memory 13.74/61.28`；msprof 采集代理在 64GB die 上常驻占用约 47GB HBM。

## Analysis

- msprof launch 模式的采集代理需要在设备上常驻缓冲/上下文，约 47GB/die；这与 vLLM 0.90 的 KV cache 申请叠加后，剩余显存不足。
- 这不是 vLLM 的 KV 计算错误，而是 profiling 工具占用导致 WorkerProc 无法初始化。
- 同服务的 torch profiler 运行时挂接（`/start_profile` / `/stop_profile`）只在采集窗口内占用约 1~2GB，不改变服务的显存基线，因此可在该配置下采数。

## Change

- 用 torch profiler 运行时挂接替代 msprof launch 模式：

```bash
--profiler-config '{"profiler":"torch","torch_profiler_dir":"<PROFILE_DIR>"}'
```

```bash
curl -X POST http://127.0.0.1:<PORT>/start_profile
# 发一条 14388-token 请求
curl -X POST http://127.0.0.1:<PORT>/stop_profile
```

- 采集后可用 `torch_npu.profiler.profiler.analyse("<rank_dir>")` 离线解析，得到 `ASCEND_PROFILER_OUTPUT/kernel_details.csv`。

## Verification

- 原始贡献者实测，TP4，4 rank。
- msprof launch 模式：采集代理约 47GB/die，WorkerProc 两次初始化失败；`Free memory 13.74/61.28`，无法在该配置下采数。
- torch profiler：成功采到 4 rank 原始数据（每 rank 约 1162 个文件，落盘于容器内 profiling 目录）；离线解析 88s 产出 `kernel_details.csv`。
- 正确性：profiling 只采样不改变模型计算；未对采集期输出做逐字对比。注意 profiling 本身会带来一定扰动，绝对耗时不可直接当生产基线。

## Limits

- 仅 v0.32.0rc1、A3 64GB die、gpu-memory-utilization 0.90 实测；更大显存或更低 KV 占用时 msprof launch 可能可用，需重新确认。
- torch profiler 的 `--profiler-config` 与 `/start_profile` 路由需要服务版本支持；不同版本字段名可能不同。
- 该条目只解决“如何采到数据”，不解决 profiling 开销；算子占比可用于归因，绝对耗时需与无 profiling 对照。