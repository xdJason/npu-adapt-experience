---
type: Experience
kind: fix
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/task-queue-enable-2-graph-conflict
title: Qwen3-4B TASK_QUEUE_ENABLE=2 与 NPU 图捕获互斥致引擎拒绝启动，改 1 保图
summary: A3 上 Qwen3-4B 设 TASK_QUEUE_ENABLE=2 并启用 NPU 图捕获时 vllm-ascend 显式拒绝启动 RuntimeError Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture please export TASK_QUEUE_ENABLE=1/0（消融 P24/P26 与 300/50 战役 g4 复现）；镜像常见的队列开 2 调优路线与图捕获互斥，改 export TASK_QUEUE_ENABLE=1 保图弃队列 2 后服务正常启动并跑完全部战役，实测图收益远大于队列 2。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [task-queue-enable, cudagraph, launcher, conflict, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3-4B 在 A3 单卡双 die 上以 vllm-ascend 0.30.0 + CANN 9.2.1 起推理服务并启用 NPU 图捕获。
- 触发条件：环境变量 `TASK_QUEUE_ENABLE=2`（部分镜像/调优脚本默认开 2）叠加图捕获。引擎拒绝启动，可搜索报错：`Do not support TASK_QUEUE_ENABLE = 2 during NPU graph capture`。
- 消融 P24/P26 两次复现，300in/50out 战役 g4 再次复现。

## Analysis

- 这是 vllm-ascend 的显式校验约束（设计互斥），非崩溃缺陷：任务队列模式 2 与 NPU 图捕获不能共存，框架直接抛 RuntimeError 并提示改 1/0。
- 报错无替代建议时易被误判为配置错误；实质是两条优化路线互斥，须取其一。

## Change

```bash
export TASK_QUEUE_ENABLE=1   # 必须 1/0：=2 与 NPU 图捕获互斥
```

- 取舍：保图弃队列 2。实测图捕获收益（DP2+图9 相对无图 rate32 P99 E2E 529.5→296.1ms）远大于队列 2 的收益，故选图。=0 亦合法但本战役未测。

## Verification

- 原始贡献者实测。改前 =2 两次战役均启动失败（必现）；改后 =1 服务正常启动并跑完全部压测战役。
- 正确性：未改权重精度，输出与基线一致（输出长度自检 15000/1500=10.0000）。

## Limits

- 约束为框架显式校验，新版本可能变化；=0 路径未在本战役验证。
- 仅验证 vllm-ascend 0.30.0 + A3；与图捕获档位问题独立，见 `ee1023-graph-capture-stream-quota.md`。