---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/npu-side/checkpoint-compile-model-true-torch-mlir-missing
title: π0.5 checkpoint 自带 compile_model=true 触发 inductor 编译，镜像缺 torch_mlir 报错
summary: pi05-libero checkpoint 的 config.json 开启 compile_model=true/max-autotune，LeRobot 0.3.4 会在建模型时对 sample_actions 做 torch.compile；镜像内 torch_npu 2.7.1.post1 的 inductor 需要 torch_mlir 而不存在，predict_action_chunk 报 BackendCompilerFailed。加载前把 config.compile_model 设为 False 走 eager 后推理正常。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [torch-compile, inductor, torch-mlir, torch-npu, compile-model, pi05]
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

- 在 CANN 8.3.RC1 / torch 2.7.1 / torch_npu 2.7.1.post1 镜像上，用 LeRobot 0.3.4 + pi05.patch 加载 `pi05-libero-bf16`（由 LeRobot 0.5.2 导出的 checkpoint）做真实 LIBERO 数据推理。
- 模型权重可加载，但首次调用 `policy.predict_action_chunk(batch)` 时报错：

```text
torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:
ImportError: torch_mlir is not installed, install it first.
```

- 调用栈：`policies/pi05/modeling_pi05.py` 的 `sample_actions(...)` → `torch_npu/utils/_dynamo.py::register_inductor_npu` → `torch_npu/_inductor/__init__.py`。

## Analysis

- checkpoint 的 `config.json` 保存了 `"compile_model": true, "compile_mode": "max-autotune"`。
- LeRobot 0.3.4 的 `PI05Policy` 构造处（`modeling_pi05.py`）有 `if config.compile_model: self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)`；默认 `torch.compile` 后端为 inductor，在 torch_npu 2.7.1.post1 上进入 NPU inductor 注册流程时因镜像没有安装 `torch_mlir` 而抛 ImportError。模型首次前向即触发，与权重数值无关。

## Change

在 `PreTrainedConfig.from_pretrained(...)` 之后、构造策略之前关闭该 checkpoint 的编译开关，走 eager 推理：

```python
config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
config.device = "npu:0"
config.compile_model = False          # 镜像未安装 torch_mlir，跳过 inductor 编译
policy = PI05Policy.from_pretrained(model_path, config=config, local_files_only=True, strict=False)
```

## Verification

- 未设置 `compile_model=False` 时，`predict_action_chunk` 必然抛出上述 BackendCompilerFailed。
- 设置后 3 个真实 LIBERO 样本推理成功：输出动作 `(50,7)` float32、`finite=True`，中位延迟 240.1 / 240.0 / 239.1 ms。
- `pi05.patch` 的 NPU 融合算子未受影响，运行日志仍有 `[pi05_npu_fast] enabled: npu_rms_norm / npu_rotary_mul / npu_fusion_attention`。

## Limits

- 仅验证该镜像 + torch_npu 2.7.1.post1；未安装 `torch_mlir`，未评估 inductor 编译路径的可用性与性能收益。
- `compile_model=False` 只移除 `torch.compile(sample_actions)`；在另一套 CANN 9.2.0 + torch_npu 2.10.0 + LeRobot 0.5.2 推理补丁环境中，TorchAir 图编译路径另行验证，二者结论不可直接互推。
