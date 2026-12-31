---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/venv-numpy2-vs-image-pandas-abi
title: venv 内 numpy 2.2.6 与镜像旧 pandas ABI 冲突，import datasets 报 numpy.dtype size changed
summary: 用 --system-site-packages 建 venv 叠加 LeRobot 0.3.4 后，venv 内 numpy 2.2.6 遮蔽镜像 numpy 1.26.4，而镜像自带 pandas 按 numpy 1.x 编译，import datasets 时 pandas 抛 numpy.dtype size changed；在 venv 内升级到兼容 numpy 2 的 pandas 3.1.2 后恢复。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [numpy, pandas, venv, abi, datasets, lerobot]
stack_npu: Atlas 900 A3 / Ascend 910C（8 卡 16 die）
stack_os: Huawei Cloud EulerOS 2.0 aarch64（容器）
stack_python: "3.11.10"
stack_cann: "8.3.RC1"
stack_driver: "25.5.5"
stack_torch: "2.7.1"
stack_torch_npu: 2.7.1.post1
stack_framework: lerobot 0.3.4（b954337 + pi05.patch）+ transformers 4.53.3
updated: 2026-12-30
---

## Context

本条记录 openpi π0.5 的 LeRobot 定制适配环境，验证范围限于下述配置。

- 在训练镜像的 `PyTorch-2.7.1` 环境上执行 `python -m venv --system-site-packages <VENV>` 后安装 LeRobot 0.3.4（b954337 + pi05.patch）与 transformers 4.53.3。
- 运行 π0.5 推理脚本导入 `lerobot.configs.policies` 时，经 `lerobot.optim.optimizers` → `lerobot.datasets.utils` → `import datasets` → `import pandas` 抛错：

```text
ValueError: numpy.dtype size changed, may indicate binary incompatibility.
Expected 96 from C header, got 88 from PyObject
```

- 位置：镜像 site-packages 下 `pandas/compat/numpy/__init__.py` → `pandas/_libs/interval.pyx`。

## Analysis

- 镜像自带 numpy 1.26.4 与按 numpy 1.x 编译的 pandas；安装 lerobot 依赖时 pip 把 numpy 2.2.6 装进 venv 的 site-packages 并遮蔽镜像 numpy。
- numpy 2 的 ABI 与旧 pandas 二进制不兼容，pandas 初始化即在 interval 扩展失败。torch 2.7.1 / torch_npu 2.7.1.post1 在该 venv 下导入正常（同一次验证），冲突点是镜像旧 pandas。

## Change

在 venv 内安装兼容 numpy 2 的 pandas（实测升级到 3.1.2），不改镜像本身：

```bash
python -m pip install -U pandas
```

## Verification

- 修复后 venv 内版本：numpy 2.2.6、pandas 3.1.2、datasets 4.1.1、torch 2.7.1、torch_npu 2.7.1.post1；`lerobot.configs.policies` 与 `PI05Policy` 导入成功。
- 随后 π0.5 真实数据推理 3 个样本完成：输出 `(50,7)`、`finite=True`，中位延迟 240.1 / 240.0 / 239.1 ms。

## Limits

- 仅验证此镜像（Python 3.11.10 / numpy 1.26.4 基底）与 numpy 2.2.6；未验证其他 pandas 版本或 numpy 1.x 方案。
- 升级仅发生在 venv 内；镜像原有环境未修改。若其他依赖二进制同样按 numpy 1.x 编译，可能还需类似升级。
