---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/hccl-multirank-single-container-port
title: 单容器多 rank HCCL 初始化抢 60000 端口（EI0019/EI0015），用 lo 别名与每 rank HCCL_IF_IP 规避
summary: A3 上 Qwen3.8-27B W8A8 TP4 的 4 个 rank 共享容器网络命名空间时，HCCL 9.2.1 的 bootstrap 在同一 IP 上抢 60000 端口并报 EI0019/EI0015；给容器 lo 增加 127.0.0.2~5 别名、每 rank 设置 HCCL_IF_IP=127.0.0.{rank+2} 后 WS=4 正常建链。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: collective
status: verified
tags: [hccl, bootstrap, port-conflict, single-container, multirank, ei0019, ei0015, tp4]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.5.0"
stack_torch: "2.10.0"
stack_torch_npu: "2.10.0.post7"
stack_framework: vLLM 0.32.0 + vllm-ascend 0.32.0rc1 / HCCL 9.2.1
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C）TP=4，vLLM 0.32.0 + vllm-ascend 0.32.0rc1；4 个 rank 在同一容器内启动，容器只有一个网络接口/IP。
- 触发条件：rank 数 >1，且各 rank 没有显式隔离监听地址。
- 报文关键字：`EI0019`、`EI0015`；日志表现为 HCCL 初始化阶段 60000 端口被占用/监听失败，随后通信域建立失败。

## Analysis

- A3 驱动 UDA 按容器隔离设备，但不会给每个 rank 自动隔离网络命名空间；4 个 rank 共享同一个容器 IP。
- HCCL 9.2.1 的 bootstrap 在每个 rank 上都尝试绑定/连接 60000 端口；同一 IP 上后启动的 rank 会冲突。
- 每个 rank 使用不同的 loopback 地址即可让 bootstrap 的监听地址互不冲突；lo 别名不需要额外网卡，也不改变业务网卡。

## Change

- 在宿主机上给容器的 lo 增加 127.0.0.2~5 别名（容器 netns 内执行）：

```bash
nsenter -t <CONTAINER_PID> -n ip addr add 127.0.0.2/8 dev lo
nsenter -t <CONTAINER_PID> -n ip addr add 127.0.0.3/8 dev lo
nsenter -t <CONTAINER_PID> -n ip addr add 127.0.0.4/8 dev lo
nsenter -t <CONTAINER_PID> -n ip addr add 127.0.0.5/8 dev lo
```

- 每个 rank 启动时设置不同的 HCCL_IF_IP（rank 0~3）：

```bash
HCCL_IF_IP=127.0.0.$((RANK+2))
```

- 其余 HCCL 环境变量（`HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME`）按容器现有网卡设置；不要把 `HCCL_IF_IP` 设成宿主机内网 IP。

## Verification

- 原始贡献者实测，TP4，4 个 rank 单容器。
- 改前：HCCL 初始化阶段出现 EI0019/EI0015，通信域建链失败；4-rank 的 `npu_mm_all_reduce_base` 可用性实验无法开始。
- 改后：4 个 rank 使用 127.0.0.2~5，WS=4 全程正常；后续 4-rank 通信/MMRS 实验可以跑完。
- 正确性：本条只解决 HCCL bootstrap 的端口冲突；计算路径的正确性由对应 MMRS/算子实验覆盖。

## Limits

- 仅 4 rank 单容器、HCCL 9.2.1、A3 实测；更多 rank 需要继续增加 lo 别名地址段。
- 多容器/多机部署通常不需要该规避，因为每个 rank 有不同的网络命名空间/IP。
- 容器重建后 lo 别名会消失，需要在启动脚本中重放；不要把该操作写进模型服务镜像的持久化配置。