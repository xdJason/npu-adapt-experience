---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/setuptools-655-pep639-license-edit-install
title: pip install --no-build-isolation -e lerobot 报 invalid pyproject.toml config: project.license
summary: 镜像 venv 继承 setuptools 65.5.0，无法解析 LeRobot 0.3.4 pyproject 中 PEP 639 风格的 license = "..." 字符串，editable 安装 metadata-generation-failed；在 venv 内安装 setuptools>=71,<81（实测 80.10.2）后安装成功。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [setuptools, pyproject, pep639, editable-install, lerobot]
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

- 在训练镜像的 Python 3.11 上创建 venv 后，执行 `python -m pip install --no-build-isolation -e <LEROBOT_TRAIN_DIR>` 安装 LeRobot 0.3.4（b954337 + pi05.patch），在生成包元数据阶段失败：

```text
ValueError: invalid pyproject.toml config: `project.license`.
configuration error: `project.license` must be valid exactly by one definition (2 matches found):
    - keys:
        'file': {type: string}
      required: ['file']
    - keys:
        'text': {type: string}
      required: ['text']
error: metadata-generation-failed
```

## Analysis

- venv 继承镜像环境的 `setuptools 65.5.0`；`--no-build-isolation` 使 pip 用该旧 setuptools 解析 pyproject。
- LeRobot 0.3.4 的 `pyproject.toml` 使用 PEP 639 的 `license = "..."` 字符串写法，旧 setuptools 只接受 `{file=...}`/`{text=...}` 表形式；该仓库本身要求 `setuptools>=71,<81`。

## Change

先在 venv 内升级构建工具，再重新做 editable 安装：

```bash
python -m pip install "setuptools==80.10.2" wheel
python -m pip install --no-build-isolation -e <LEROBOT_TRAIN_DIR>
```

## Verification

- 安装完成，venv 内 `setuptools 80.10.2`、`lerobot 0.3.4`、`transformers 4.53.3`；`import lerobot` 与后续 π0.5 真实数据推理成功（3 个样本，输出 `(50,7)`、`finite=True`）。

## Limits

- 仅验证该镜像与 LeRobot 0.3.4 的 pyproject；其他使用 PEP 639 写法的仓库同样需要较新 setuptools。
- 因为使用了 `--no-build-isolation`，构建依赖需要手动保证（setuptools、wheel）；若去掉该参数则应改由 pip 隔离环境安装。
