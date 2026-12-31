---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/cann-920-toolkit-missing-libhccl-install-a3-ops
title: CANN 9.2.0 仅装 toolkit 时导入 torch_npu 报 libhccl.so 缺失：补装 Ascend-cann-A3-ops
summary: Atlas A3（Ascend 910C）自定义路径安装 CANN 9.2.0 toolkit 后，Python 导入 torch_npu 报 libhccl.so cannot open shared object file；同版本 A3 ops 包才提供 libhccl.so，补装并重新 source set_env.sh 后 16 个 die 可用。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [cann, hccl, a3-ops, torch-npu, libhccl]
stack_npu: Atlas 900 A3 / Ascend 910C（8 卡 16 die）
stack_os: Huawei Cloud EulerOS 2.0 aarch64
stack_python: "3.12.16"
stack_cann: "9.2.0"
stack_driver: "25.5.5"
stack_torch: "2.10.0"
stack_torch_npu: 2.10.0.post7
stack_framework: lerobot 0.5.2（b74a551 + 推理补丁）+ transformers 5.5.4
updated: 2026-12-30
---

## Context

本条记录 openpi π0.5 的 LeRobot 定制适配环境，验证范围限于下述配置。

- 在 Atlas 900 A3（Ascend 910C，8 卡 16 die）上准备 π0.5 推理环境：Python 3.12.16 虚拟环境内安装 `torch 2.10.0` 与 `torch_npu 2.10.0.post7`。
- 按 CANN 9.2.0 文档只安装 `Ascend-cann-toolkit_9.2.0_linux-aarch64.run` 到自定义安装目录并 `source` 了 `set_env.sh`，随后导入 `torch_npu` 失败：

```text
ImportError: libhccl.so: cannot open shared object file: No such file or directory
...
RuntimeError: Failed to load the backend extension: torch_npu.
```

## Analysis

- toolkit 安装日志显示只安装了 `cann-hcomm` 子包，没有安装 `cann-hccl`。
- `<CANN_INSTALL_PATH>/cann-9.2.0/lib64/` 下只有 `libhccl_v2.so`、`libhccl_alg.so`、`libhccl_plf.so`、`libhccl_legacy.so` 及 `libhccl_fwk.so -> libhcomm.so`，没有 torch_npu 链接所需的 `libhccl.so`。
- CANN 9.2.0 中 HCCL 以独立包发布，A3 对应 `Ascend-cann-A3-ops_9.2.0_linux-aarch64.run`。补装该包后 `.../cann-9.2.0/aarch64-linux/lib64/libhccl.so` 出现，问题消失。属安装包缺失而非 `LD_LIBRARY_PATH` 问题。

## Change

从官方渠道下载同版本的 A3 ops 包，核验来源与完整性后再安装。将 CANN_INSTALL_PATH 设为 toolkit 的安装路径，然后重新加载环境。

```bash
chmod +x Ascend-cann-A3-ops_9.2.0_linux-aarch64.run
./Ascend-cann-A3-ops_9.2.0_linux-aarch64.run --install --install-path="${CANN_INSTALL_PATH:?}" --quiet
source "$CANN_INSTALL_PATH/cann/set_env.sh"
```

## Verification

- 补装后 `<CANN_INSTALL_PATH>` 下找到 `aarch64-linux/lib64/libhccl.so`。
- 同一 Python 环境 `import torch, torch_npu` 成功：`torch 2.10.0+cpu`、`torch_npu 2.10.0.post7`、`is_available=True`、`device_count=16`；在 `npu:0` 上执行 1024×1024 矩阵乘正常。
- 该环境随后完成 π0.5 的 BF16 推理基准（eager 与 TorchAir 路径各 300 次测量请求，见图编译相关说明）。

## Limits

- 仅验证 CANN 9.2.0 toolkit + Ascend-cann-A3-ops 9.2.0 + 驱动 25.5.5 + Huawei Cloud EulerOS 2.0 aarch64（Ascend 910C）。其他芯片（如 A2/910B）的 ops 包名不同，未验证。
- 未测试 CANN 其他版本是否把 HCCL 合并进 toolkit，或单独安装 `cann-hccl` 包是否可行。
