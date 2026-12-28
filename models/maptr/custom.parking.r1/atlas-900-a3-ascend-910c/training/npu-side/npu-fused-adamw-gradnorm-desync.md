---
type: Experience
kind: optimization
id: maptr/custom.parking.r1/atlas-900-a3-ascend-910c/training/npu-side/npu-fused-adamw-gradnorm-desync
title: AdamW 单张量路径 2044 次 .item()/step 与逐 iter grad_norm 同步：NpuFusedAdamW + 降频记录
summary: torch 2.1 foreach/fused 设备白名单不含 NPU，AdamW 退化为单张量路径，每 step 实测 2044 次 `.item()`（Optimizer.step 相关设备空闲 gap 46.9 ms）；mmcv OptimizerHook 每 iter `float(grad_norm)` 再引入 13.7 ms gap。注册 `NpuFusedAdamW` 并新增 `NpuOptimizerHook` 把 grad_norm 记录降到每 log_interval 个 iter 一次，裁剪数学不变。
model: maptr
version: custom.parking.r1
target: atlas-900-a3-ascend-910c
stage: training
side: npu-side
category: operator
status: verified
tags: [optimizer, adamw, npufusedadamw, host-sync, grad-norm, optimizer-hook, mmcv, maptr, architecture-related, bevdepth]
stack_npu: Atlas 900 A3 / Ascend 910C（单机 8 卡 16 die，profiling 场景）
stack_os: unknown
stack_python: "3.11.14"
stack_cann: "8.5.0"
stack_driver: unknown
stack_torch: "2.1.0"
stack_torch_npu: unknown
stack_framework: mmdet3d 1.0.0rc4 + mmcv 1.5.2~1.8.0 + mx-driving 1.0.0
updated: 2026-12-28
---

## Context

- 泊车地图预标注定制工程使用 MapTR 风格的地图预测头和 BEVDepth 系视角变换。与 MapTR 的关系为架构关联，未确认直接派生。
- 单机 8 卡 16 die 训练 profiling（主步 1417.4 ms）中，优化器与梯度裁剪链路出现高频 host-device 同步：
  - 配置为 `optimizer = dict(type='AdamW', lr=..., weight_decay=...)` + `optimizer_config = dict(grad_clip=dict(max_norm=25, norm_type=2))`；
  - Optimizer.step 相关设备空闲 gap 46.9 ms，梯度裁剪与 `aten::_foreach_norm` 相关 gap 13.7 ms。

## Analysis

- 事实：torch 2.1 的 foreach/fused 实现按设备白名单启用（`['cuda', 'xpu', 'privateuseone']`），NPU 不在其中，`AdamW` 退化为单张量路径；单张量路径每参数执行一次 `_get_value(step)`（即 `.item()`），本工程 2044 个参数实测每 step 2044 次标量同步。
- 事实：mmcv `OptimizerHook.after_train_iter` 每个 iter 执行 `float(grad_norm)`，触发一次 device sync；`clip_grads` 内的 `aten::_foreach_norm` 与之叠加造成 13.7 ms 空闲 gap。
- 推断：两类同步都随参数量线性放大，是设备不在 foreach/fused 白名单时 mmdet/mmcv 训练的通用开销点；torch_npu 自带的融合优化器可整体消除前一类，后一类只需把记录降频而不改变裁剪行为。

## Change

- 新增 `e2e/projects/mmdet3d_plugin/core/npu_optim.py`：
  - 将 `torch_npu.optim.NpuFusedAdamW` 注册进 mmcv `OPTIMIZERS`（非 NPU 环境 import 失败时保持可用，注册前检查避免重复注册）；
  - 新增 `NpuOptimizerHook(OptimizerHook)`：`grad_clip` 与 `detect_anomalous_params` 语义与 mmcv 版一致，裁剪每个 iter 照常执行，仅把 `float(grad_norm)` 的日志记录降到每 `log_interval` 个 iter 一次（`log_interval<=0` 表示从不记录）。
- 配置改动：`optimizer.type='NpuFusedAdamW'`，`optimizer_config.type='NpuOptimizerHook'`、`log_interval=50`；`log_vars` 数值校验等其余训练配置不变。
- 路径为相对工程根的占位描述，实际以定制工程为准。

## Verification

- 对照条件：同机 8 卡 16 die、同配置同数据，改动前后各采集 step 级 profiling；正确性上 loss 对齐基线不变。
- 改动前：`.item()` 2044 次/step（Optimizer.step 相关设备空闲 gap 46.9 ms）；逐 iter `float(grad_norm)` 与 `_foreach_norm` 相关 gap 13.7 ms。
- 改动后：融合优化器单步更新无逐参数标量同步，grad_norm 每 50 iter 记录一次新值（中间 iter 日志为 LogBuffer 重复上一次值，属预期）；训练按原计划收敛，loss 曲线与改动前对齐。
- 组合端到端吞吐（与 `../npu-side/parse-losses-per-item-allreduce-merge.md` 合并计算）：交集中排除首个 iter，NPU 平均 1.4 s/iter，GPU 平均 1.8 s/iter，GPU/NPU=1.28。

## Limits

- 本条未单独计量去掉 46.9+13.7 ms gap 后的端到端节省：端到端 1.4 s/iter 为两条优化组合的结果，未做单变量拆分归因。
- grad_norm 降频后，日志中间 iter 的 grad_norm 是重复值，不能用于逐 iter 异常诊断；需要逐 iter 真实时设 `log_interval=1`（恢复每 iter 一次同步）。
- 裁剪梯度数学不变，但 `NpuFusedAdamW` 与原版 AdamW 的数值实现存在融合序差异，本轮以 loss 曲线对齐作回归，未做逐参数权重比对。
- 实测限于该定制工程（2044 参数、torch 2.1 + CANN 8.5.0）；torch 后续版本将 NPU 纳入 foreach 白名单或更新 mmcv 行为时需重验，未在原版 MapTR 上复验。
