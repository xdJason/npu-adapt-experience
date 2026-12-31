---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/image-py311-vs-lerobot-052-requires-py312
title: Python 3.11 镜像无法安装 LeRobot 0.5.2 推理栈：用同仓库 LeRobot 0.3.4（≥3.10）加载 π0.5 权重做推理
summary: 训练镜像自带 Python 3.11.10 与 torch 2.7.1 / torch_npu 2.7.1.post1，而 π0.5 的 LeRobot 0.5.2 + 推理补丁要求 requires-python >=3.12；不升级镜像组件的替代是使用 LeRobot 0.3.4（b954337 + pi05.patch）+ transformers fix/lerobot_openpi 加载同一 pi05-libero 权重，eager 推理输出 (50,7) 动作块。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [lerobot, python-version, requires-python, pi05, inference]
stack_npu: Atlas 900 A3 / Ascend 910C（8 卡 16 die）
stack_os: Huawei Cloud EulerOS 2.0 aarch64（容器）
stack_python: "3.11.10"
stack_cann: "8.3.RC1"
stack_driver: "25.5.5"
stack_torch: "2.7.1"
stack_torch_npu: 2.7.1.post1
stack_framework: lerobot 0.3.4（b954337 + pi05.patch）+ transformers 4.53.3（fix/lerobot_openpi）
updated: 2026-12-30
---

## Context

本条记录 openpi π0.5 的 LeRobot 定制适配环境，验证范围限于下述配置。

- 在 CANN 8.3.RC1 / Python 3.11.10 / torch 2.7.1 / torch_npu 2.7.1.post1 / torchvision 0.22.1 的训练镜像上部署 π0.5 推理（不升级镜像自带组件）。
- DrivingSDK Pi-0.5 推理目录的 LeRobot 推理补丁基于 LeRobot 0.5.2；其 `pyproject.toml` 声明 `version = "0.5.2"` 与 `requires-python = ">=3.12"`，无法在该 Python 3.11 镜像直接安装。

## Analysis

- 镜像 Python 3.11.10，不满足 LeRobot 0.5.2 的 `>=3.12`；镜像 torch_npu 为 2.7.1.post1，而推理补丁 README 的验证环境是 CANN 9.2.0 + Python 3.12 + torch/torch_npu 2.10.0，直接套用需要升级多项组件。
- 仓库内同一 Pi-0.5 示例的训练主路径使用 LeRobot 点 0.3.4（`requires-python >=3.10`）+ `pi05.patch`，其 processor 注册名与 pi05-libero 0.5.2 checkpoint 的 `policy_preprocessor.json` / `policy_postprocessor.json` 一致（rename_observations_processor、normalizer_processor、pi05_prepare_state_tokenizer_processor_step、tokenizer_processor、device_processor、unnormalizer_processor）；该 checkpoint `model.safetensors` 的 812 个张量带 `model.` 前缀，可直接对 0.3.4 的 `PI05Policy` 加载。

## Change

在镜像自带 `PyTorch-2.7.1` 环境上创建 venv（`--system-site-packages` 复用镜像 torch/torch_npu/torchvision），叠加两个公开仓库的固定 commit：

```bash
python -m venv --system-site-packages <VENV>
source <VENV>/bin/activate
python -m pip install --no-build-isolation -e <TRANSFORMERS_DEEP_BRANCH_DIR>   # transformers 4.53.3（fix/lerobot_openpi）
python -m pip install --no-build-isolation -e <LEROBOT_TRAIN_PI05_DIR>          # lerobot 0.3.4（b954337 + pi05.patch）
```

推理脚本按下面的关键调用加载权重与前/后处理（tokenizer 与 device 用本地/ npu 覆盖）：

```python
from lerobot.configs.policies import PreTrainedConfig
config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
config.device = "npu:0"
config.compile_model = False
policy = PI05Policy.from_pretrained(model_path, config=config, local_files_only=True, strict=False)
policy.to("npu:0"); policy.eval()
pre, post = make_pre_post_processors(
    policy_cfg=config, pretrained_path=model_path,
    preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer_path},
                            "device_processor": {"device": "npu:0"}})
```

## Verification

- 权重加载 72.6 s（checkpoint 14.7 GB fp32）；只缺 1 个 key `model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight`，`strict=False` 下其余 811 个张量加载成功。
- 真实 LIBERO 数据 3 个样本（ep0/frame0、ep1/frame50、ep2/frame100）推理成功：`actions` 形状均为 (50,7) float32、数值有限，单次推理中位延迟 240.1 / 240.0 / 239.1 ms（repeats=3，npu:0）。

## Limits

- 仅验证该 CANN 8.3.RC1 / Python 3.11.10 / torch 2.7.1 / torch_npu 2.7.1.post1 镜像；未验证 LeRobot 0.5.2 推理补丁的 TorchAir/INT8/AB2 优化路径（其声明需要 3.12 与 torch/torch_npu 2.10.0）。
- 未与 LeRobot 0.5.2 推理栈做输出逐点一致性对比；缺失的 `embed_tokens.weight` 依赖与共享权重绑定，未单独验证替换行为。
