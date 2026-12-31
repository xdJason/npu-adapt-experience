---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/cann-tbe-import-missing-python-deps
title: 新虚拟环境 import tbe 报 No module named 'decorator'：补齐 CANN tbe 的 Python 第三方依赖
summary: 新建 Python 3.12 虚拟环境安装 CANN 9.2.0 与 torch/torch_npu 后，π0.5 的 TorchAir 图编译路径导入 tbe 因缺 decorator（及 attrs、cloudpickle、psutil、protobuf 等）失败；补装这些包后 import tbe 通过，TorchAir 基准跑通。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [cann, tbe, torchair, decorator, python-deps]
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

- π0.5 的推理优化补丁在图编译路径需要导入 `tbe`。在新建的 Python 3.12.16 虚拟环境中装好 CANN 9.2.0、`torch 2.10.0`、`torch_npu 2.10.0.post7` 后，执行 `import tbe` 抛出：

```text
ModuleNotFoundError: No module named 'decorator'
```

- 异常栈落在 `tbe/tvm/target/generic_func.py` 的 `from decorator import decorate`。

## Analysis

- 虚拟环境只安装了 torch/torch_npu，CANN 自带的 tbe Python 源码还依赖第三方包（`decorator`、`attrs`、`cloudpickle`、`psutil`、`protobuf` 等），CANN 安装程序不会把这些装进新虚拟环境。
- 问题在 CPU 侧导入阶段，与 NPU 驱动和算子无关。

## Change

在同一个虚拟环境中补装这些第三方包：

```bash
python -m pip install decorator attrs cloudpickle psutil protobuf
```

## Verification

- 补装后 `import tbe` 成功（仅有若干 SyntaxWarning），不再报缺包。
- 随后带 TorchAir 图编译的 BF16 推理基准在该环境正常执行：warmup 10 组 / iterations 100 组，共 300 个测量请求，`weighted_mean_ms=54.78`。

## Limits

- 仅验证 Python 3.12.16 + CANN 9.2.0 下这组依赖；不同 CANN 版本的 tbe 依赖集合可能不同。
- 安装前环境中已有 torch 带来的 numpy/sympy 等，以及后装的 lerobot 带来的 scipy；未单独验证最小可运行依赖集合。
