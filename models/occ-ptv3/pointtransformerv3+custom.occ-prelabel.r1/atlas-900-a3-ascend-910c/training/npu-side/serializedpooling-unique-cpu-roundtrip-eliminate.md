---
type: Experience
kind: optimization
id: occ-ptv3/pointtransformerv3+custom.occ-prelabel.r1/atlas-900-a3-ascend-910c/training/npu-side/serializedpooling-unique-cpu-roundtrip-eliminate
title: SerializedPooling 逐层 torch.unique 全体搬运 CPU（109ms/次）→ sort+diff+cumsum 全 NPU 向量化
summary: PTv3 每个 SerializedPooling 的分组统计原实现把 serialized code 整体 `.cpu()` 跑 torch.unique 再 `.npu()` 回传，cluster/counts 还转 float 参与排序；改为 torch.sort(stable) 后相邻 diff 找分组边界、cumsum 得 cluster、scatter_add 得 counts，head_indices 用 nonzero 提取，segment_csr 换 mx_driving.scatter_*，全程留在 NPU，提交口径单次 unique 109ms→<5ms，端到端达到 GPU 的 0.9 倍。
model: occ-ptv3
version: pointtransformerv3+custom.occ-prelabel.r1
target: atlas-900-a3-ascend-910c
stage: training
side: npu-side
category: operator
status: verified
tags: [ptv3, serialized-pooling, unique, host-sync, d2h-h2d, scatter, sort, mx-driving, pointcept]
stack_npu: Atlas 900 A3 / Ascend 910C（单机 8 卡 16 die 训练）
stack_os: Ubuntu 22.04（GPU 基线 20.04）
stack_python: "3.11（GPU 3.10）"
stack_cann: "8.5.0"
stack_driver: unknown
stack_torch: "2.1.0"
stack_torch_npu: "2.1.0.post17"
stack_framework: Pointcept（自研定制）+ mx-driving 1.0.0 + torch_scatter 2.1.2
updated: 2026-12-31
---

## Context

- OCC 预标注定制工程使用 PointTransformerV3（PT-v3m1）做 lidarseg 语义分割，encoder 4 个 stage 每 stage 先经过 SerializedPooling（stride=2）下采样，decoder 侧对应 SerializedUnpooling。与 PointTransformerV3 开源仓为直接派生，定制点在数据管线与类别体系。
- 单机 8 卡 16 die 训练（bs 64、grid 0.04）初期 NPU 吞吐显著低于 GPU 基线。profiling 与算子打点定位到 SerializedPooling 内的分组统计链路：原版 `torch.unique(code[0], sorted=True, return_inverse=True, return_counts=True)` 在 NPU 上慢，适配者先以 `code[0].cpu()` 搬 CPU 计算再 `.npu()` 回传的方式跑通多卡（提交 ae276da），但每次池化引入整点云级 D2H/H2D 往返与 host 同步。
- 优化指标：SerializedPooling 单次分组统计耗时；基线为提交注释口径的 torch.unique 109ms/次（CPU 往返路径），目标为消除 CPU 往返并降低 unique 本身耗时。

## Analysis

- 事实：原实现中 `code[0].cpu()` 触发全量 D2H 同步拷贝，`torch.unique` 的 CPU 实现对百万级点（bs 64、grid 0.04 时单次池化输入点数百万级）排序去重耗时长，结果 `cluster = cluster.npu().to(torch.float)`、`counts = counts.npu()` 再搬回 NPU 且转 float——后续 `torch.sort(cluster)` 又把 int64 分组 id 升为 float 参与排序，引入一次额外大张量排序与 dtype 转换。
- 推断：分组信息完全可以在 NPU 上用 sort+diff 获得——code 右移对齐后同组 code 值相等，稳定排序后相邻元素差即分组边界；cluster 用边界布尔量 cumsum 得到，counts 用 scatter_add 聚合，均是小算子组合，避免 unique 的同步语义与 CPU 往返。
- 已排除：并非 HCCL 通信瓶颈（该链路无集合通信）；也非 spconv 主干算子耗时（CPE 子流形卷积走 mx_driving 正常）。

## Change

- `point_transformer_v3m1_base.py` SerializedPooling.forward 重写分组统计（工程内直接修改，未改上游包）：
  - `sorted_code_0, sort_indices_0 = torch.sort(code[0].float(), stable=True)`（float 排序规避 NPU int64 sort 慢的问题，排序结果转回 long）；
  - `new_group = torch.cat([ones(1,bool), sorted_code_0[1:] != sorted_code_0[:-1]])` 找分组边界；`cluster_sorted = new_group.long().cumsum(0) - 1` 得排序序下分组 id；`cluster[sort_indices_0] = cluster_sorted` 映射回原始点序；
  - `head_indices = sort_indices_0[new_group.nonzero(as_tuple=True)[0]]` 取各组首点；`counts` 用 `scatter_add_(0, cluster_sorted, ones_like)` 聚合；
  - 特征/坐标聚合由 `torch_scatter.segment_csr` 改为 `mx_driving.scatter_mean/scatter_max`（int32 索引），segment_csr 在 NPU 无原生实现（同 `../inference/npu-side/segment-csr-cpu-fallback.md` 的根因，训练侧改用 mx_driving 而非 CPU 回退）；
  - inverse 生成改 `torch.argsort(code.float(), dim=1, stable=True)` + scatter 的 src 用 `unsqueeze(0).expand` 替代 `repeat`。
- 同批改动还包括 serialization order 数量 4→2、get_padding_and_inverse 向量化、逐 step empty_cache 降频（`structure.py`/`engines/train.py`），各自单独成条经验，不在本条展开。
- 路径为相对工程根的占位描述，实际以定制工程为准。

## Verification

- 对照条件：同机 8 卡 16 die、同配置同数据（bs 64 / grid 0.04），改动前后对比训练吞吐与收敛行为。
- 性能（提交注释口径）：SerializedPooling 单次分组统计 109ms → <5ms；端到端吞吐达到 GPU 基线的 0.9 倍（GPU 平均 1.0 基准，NPU 0.9）。原始 profiling 截图未随提交留存，数字以提交信息与工程记录为证据级别"原始贡献者实测"。
- 正确性：泊车场景训练跑通且 loss 正常下降（相邻提交 33a648d 记录 epoch 全部完成后评测跑通）；池化输出 head_indices/cluster 语义与原版一致（同组首点 + 组 id），未做逐张量 diff 断言，以端到端 loss/评测指标对齐作回归。

## Limits

- 109ms→<5ms 为提交注释口径的单项数字，未随附独立 profiling 文件；端到端 0.9 GPU 为与 serialization order 4→2、empty_cache 降频等同期改动组合的结果，未做单变量拆分归因。
- cluster/counts 聚合路径依赖 `torch.sort(stable=True)` 的稳定语义：NPU 上 float stable sort 与 CPU unique(sorted=True) 在分组顺序上等价，但未做逐点断言；若上游改变 shuffle_orders 语义需重验。
- mx_driving.scatter_max/scatter_mean 的数值实现与 torch_scatter.segment_csr 存在算子序差异，本轮以 loss 对齐作回归，未逐参数比对。
- 实测限于该定制工程（bs 64、grid 0.04、torch 2.1 + CANN 8.5.0 + mx-driving 1.0.0）；点数规模更小、卡数更少时收益按比例缩小；未在开源原版 PointTransformerV3 上复验。
