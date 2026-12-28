---
type: Experience
kind: optimization
id: maptr/custom.parking.r1/atlas-900-a3-ascend-910c/training/npu-side/parse-losses-per-item-allreduce-merge
title: _parse_losses 逐 loss 项零载荷 all_reduce 合并为一次 stack+all_reduce
summary: mmdet 原版 `_parse_losses` 对每个 loss 项各做一次 1 元素 all_reduce 加各一次 `.item()`，32 次零载荷通信每 step 耗 289.3 ms（占通信总耗时 86.5%）；改为一次 stack + 一次 all_reduce + 一次 `tolist()`，log_vars 数值与原版一致，数量校验保留首 iter 快速失败。
model: maptr
version: custom.parking.r1
target: atlas-900-a3-ascend-910c
stage: training
side: npu-side
category: collective
status: verified
tags: [allreduce, parse-losses, zero-payload, host-sync, mmdet, maptr, architecture-related, bevdepth]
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
- 单机 8 卡 16 die 训练 profiling 中，主步 1417.4 ms；loss 日志归约链路（`_parse_losses`，mmdet/models/detectors/base.py）出现大量零载荷集合通信与 host 同步：
  - 对 `len(log_vars)` 做 1 元素 all_reduce，随后 `assert` 比较触发 device sync；
  - 对每个 loss 项各做一次 1 元素 all_reduce，再各做一次 `.item()`。
- 优化指标：`_parse_losses` 内集合通信与同步耗时；基线为 32 次零载荷通信每 step 289.3 ms，占该 step 通信总耗时的 86.5%。

## Analysis

- 事实：loss 项数量随配置固定（本工程 32 个/step），每项 1 元素 all_reduce 属零载荷小报文，通信发起与等待开销远大于数据量本身；`.item()` 与 assert 触发的 device sync 使 host 在集合通信点阻塞等待最慢 rank，其中 assert 处 `is_nonzero -> item -> _local_scalar_dense` 单次阻塞 225 ms（等最慢 rank 到达集合通信点）。
- 推断：该模式随 loss 项数量线性放大，是 mmdet 系模型在多卡 NPU 训练的通用开销点；合并为单次 all_reduce 后每次 step 只有一次集合通信与一次 host 同步。
- 已排除：并非 HCCL 带宽或组网问题（报文为零载荷，带宽非瓶颈）；也非 loss 数值计算本身的耗时。

## Change

- 在 `e2e/mmdet3d/models/detectors/base.py` 新增覆盖版 `_parse_losses`（工程内直接修改，未改 mmdet 包）：
  - 逐项整理 log_vars 后 `torch.stack` 成一维张量，`div_(world_size)` 后一次 `dist.all_reduce`，再用一次 `tolist()` 转标量，log_vars 数值与原版逐项 mean 后一致；
  - `len(log_vars)` 的跨 rank 一致性校验只在第一次调用时执行（实例属性标记），保留原版"各 rank loss 项数量不一致时快速失败而不是死等"的保护；
  - 非分布式场景保持原语义（直接 `.item()`）。
- 路径为相对工程根的占位描述，实际以定制工程为准。

## Verification

- 对照条件：同机 8 卡 16 die、同配置同数据，改动前后各采集 step 级 profiling，统计口径为单 step `_parse_losses` 链路的集合通信与同步耗时。
- 基线（改动前）：32 次零载荷通信每 step 289.3 ms，占通信总耗时 86.5%；assert 处单次同步阻塞 225 ms。
- 改动后：每 step 仅一次 all_reduce + 一次 `tolist()` 同步；log_vars 数值与原版一致（同 step 对比逐键相等）。组合优化（含配套优化器项）后端到端吞吐：交集中排除首个 iter，NPU 平均 1.4 s/iter，GPU 平均 1.8 s/iter，GPU/NPU=1.28。

## Limits

- 本条未单独计量合并后 `_parse_losses` 链路的端到端节省值：289.3 ms/86.5% 为改动前 profiling 证据，端到端 1.4 s/iter 为与优化器项（`../npu-side/npu-fused-adamw-gradnorm-desync.md`）组合后的结果，两项收益未拆分归因。
- 校验只在首 iter 执行一次：若训练中途某 rank 动态增减 loss 项，不会再被该保护拦截（mmdet 原版行为为每 iter 校验）。
- 实测限于该定制工程（32 个 loss 项、8 卡 16 die、torch 2.1 + CANN 8.5.0）；loss 项数量更少或卡数更少时收益按比例缩小，未在原版 MapTR 上复验。
