---
type: Experience
kind: fix
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/hbm-residual-process-cleanup
title: Qwen3-4B 残留 vllm 进程占 HBM 致 Engine core initialization failed 被误判配置错误，启动前确认并释放本任务残留占用
summary: A3 双 die 上 Qwen3-4B 异常退出后，残留 vLLM 进程仍占用 HBM，再次启动报 Engine core initialization failed。用 npu-smi 核对占用情况，释放本次实验的残留占用后启动恢复。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: environment
status: verified
tags: [hbm, residual-process, zombie, npu-smi, proc-mem, init-failed, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_939x）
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

- Qwen3-4B 在 A3 单卡双 die 容器内反复起停做调优实验。
- 触发条件：上一次实验异常退出，残留 vllm 进程仍持有设备 HBM。再启动报 `Engine core initialization failed`，容易被误判为“配置不支持/初始化失败”。

## Analysis

- 容器 PID 1 为 `sleep infinity`。此处应排查仍在运行并占用 HBM 的残留进程，不能仅依据僵尸进程数量判断显存占用。
- 已排除假设：草稿权重损坏、k 值过大、真 HBM 不足（清进程后即恢复）、--disable-log-requests 干扰（移除后仍复现）。

## Change

- 实验中用 `npu-smi` 检查两个 die 的进程占用。以下为只读示例，卡号和 die 号按实际分配替换。

```bash
npu-smi info -t proc-mem -i 4 -c 0
npu-smi info -t proc-mem -i 4 -c 1
```

- 安全复用时，用任务记录、容器、进程属主及启动时间核实归属，注意容器内外 PID 可能不同。只通过本任务的管理工具停止确认属于上次实验的残留服务。无法确认时不要终止进程，联系管理员。
- 复查本任务残留占用已释放再启动。共享设备无需清空其他任务，也不要求整卡 HBM 归零。

## Verification

- 原始贡献者实测。原实验清理残留进程后，后续实验未再出现 Engine core initialization failed；收尾 HBM 归零、`No process in device`。
- 正确性：不涉及权重/输出，无精度风险。

## Limits

- kill 不 reap 僵尸，长期运行僵尸仍累积（不影响设备），需改 PID1 或重启容器根治。
- 卡索引/die 号与 HBM 阈值是环境特化参数，须参数化；清理范围限定指定 die，勿动他人服务。容器形态特定。