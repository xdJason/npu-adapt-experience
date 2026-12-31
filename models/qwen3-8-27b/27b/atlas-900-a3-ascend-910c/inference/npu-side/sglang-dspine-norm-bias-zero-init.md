---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-dspine-norm-bias-zero-init
title: SGLang DSpine 报 22 个 norm bias 缺失或非有限值，post_load_weights 零初始化
summary: A3 上加载 DSpine 草稿模型时报 Missing or non-finite DSPINE backbone weights，涉及 22 个 norm bias；checkpoint 本身没有该 bias，RSSNorm 类也不带 bias，属于 NPU 加载路径未初始化。在 dspine.py 的 post_load_weights 前置零值补丁后服务正常加载。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: numerics
status: verified
tags: [sglang, dspine, norm-bias, weight-loading, numerics, zero-init, bring-up]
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

- 场景：Qwen3.8-27B W8A8 + DSpine b16，A3 TP=4，SGLang main-cann9.2.0-a3。
- 触发条件：加载 DSpine 草稿模型权重时。
- 报错关键字：`Missing or non-finite DSPINE backbone weights`；报错清单涉及 22 个 norm bias。

## Analysis

- 这些 norm bias 不在 checkpoint 中；对应的 RMSNorm 类本身也不带 bias，数学上应为 0。
- NPU 加载路径在构造这些 norm 模块后没有显式把 bias 置零，导致残留未初始化/非有限值，加载后校验失败。
- 这不是权重文件损坏，也不是量化误差；补零在语义上等价于“无 bias”的 RMSNorm，属于加载路径的缺失初始化。

## Change

- 在 `sglang/srt/models/dspine.py`（或对应 DSpine 模型实现）的 `post_load_weights` 中，在校验/前向前把缺失的 norm bias 零初始化；用带标记的补丁，便于上游一旦修复后移除。

```python
# 伪代码：对 checkpoint 未提供的 norm bias 置零
for name, param in model.named_parameters():
    if name.endswith("norm.weight.bias") or name.endswith("norm.bias"):
        if param is not None and not torch.isfinite(param).all():
            param.data.zero_()
```

- 更稳妥的做法是检查 `state_dict` 中缺少的 bias 键并逐个 `zero_()`，同时保留“缺失列表”日志，确认只影响 22 个 norm bias。

## Verification

- 原始贡献者实测，A3 TP=4，DSpine b16。
- 改前：加载 DSpine 时直接报 `Missing or non-finite DSPINE backbone weights`，服务未启动。
- 改后：零初始化缺失的 norm bias，服务成功加载；full 图模式下 100 条请求完成，输出正常（非全零/非乱码）。
- 正确性：该补丁只影响数学上应为 0 的 bias；未单独做逐字输出对比，服务输出正常是本次的验证依据。

## Limits

- 仅 DSpine b16 / 该 SGLang 版本实测；其他 DSpine 变体或其他模型不一定有同样的 norm bias 结构。
- 该补丁是加载路径的 workaround，根因在模型构造/加载逻辑；上游修复后应删除。
- 需要确认 checkpoint 中确实没有这些 bias；如果某个模型显式提供了非零 bias，不能用“统一置零”覆盖。