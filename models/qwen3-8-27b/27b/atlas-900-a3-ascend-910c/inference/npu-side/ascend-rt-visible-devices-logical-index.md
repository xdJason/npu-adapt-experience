---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/ascend-rt-visible-devices-logical-index
title: 容器挂载 davinci4-7 时 ASCEND_RT_VISIBLE_DEVICES 必须写逻辑号 0,1,2,3
summary: A3 容器挂载 davinci4-7 四个 die、却把 ASCEND_RT_VISIBLE_DEVICES 写成 4,5,6,7 时，worker 初始化报 rtGetDeviceCount: no valid device；改为容器内逻辑号 0,1,2,3 后 4 个 rank 正常启动。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: environment
status: verified
tags: [ascend-rt-visible-devices, container, device-mapping, launcher, rtgetdevicecount, tp4]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: 9.3.0.P257
stack_driver: 26.1.1.1
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: vLLM 0.34.0 + vllm-ascend 0.34.0rc1 (A3 image)
updated: 2026-12-30
---

## Context

- 场景：A3 容器只挂载 davinci4-7 四个 die，容器内启动 Qwen3.8-27B W8A8 TP4。
- 触发条件：`ASCEND_RT_VISIBLE_DEVICES` 被写成宿主机物理号 `4,5,6,7`。
- 报错关键字：`rtGetDeviceCount: no valid device`，worker 初始化失败，服务未启动。

## Analysis

- `ASCEND_RT_VISIBLE_DEVICES` 是容器内可见设备的逻辑序号，不是宿主机 `/dev/davinciN` 的物理编号。
- 容器只挂载了 4 个设备时，容器内可见的逻辑编号是 0~3；写 4~7 会指向不存在的逻辑设备，运行时在 worker 初始化阶段返回 `no valid device`。
- 这与模型/CANN 版本无关，是容器设备映射与可见列表不一致。

## Change

```bash
# 容器挂载 davinci4-7 时
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

# 不要写宿主机物理号：
# export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
```

## Verification

- 原始贡献者实测，容器挂载 davinci4-7，TP4。
- 改前：`ASCEND_RT_VISIBLE_DEVICES=4,5,6,7`，worker 报 `rtGetDeviceCount: no valid device`，服务启动失败。
- 改后：`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，4 个 rank 正常初始化，服务完成压测。
- 正确性：本条是设备可见性配置，不影响模型计算；模型输出未单独对比。

## Limits

- 仅说明“单容器挂载 4 个 die 时写逻辑号 0~3”的情况；多容器/多机映射需按各自容器内的可见设备重新确认。
- 如果容器内做了设备重映射或使用了昇腾虚拟化，逻辑号可能不同，以容器内 `npu-smi info` 为准。
- 不要把该规则与 `HCCL_IF_IP` 等网络环境变量混淆。