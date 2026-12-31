---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/training/cpu-side/lerobot-train-policy-repo-id-does-not-load-pretrained
title: π0.5 训练脚本的 --policy.repo_id 不加载预训练权重，应改用 --policy.pretrained_path
summary: DrivingSDK Pi-0.5 的 train_performance.sh 把权重目录传给 --policy.repo_id；LeRobot 0.3.4 中该字段只用于推送 Hub，不会调用 from_pretrained。改为 --policy.pretrained_path=<pi05_base 本地目录> 后成功加载预训练权重并开始训练。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: launcher
status: verified
tags: [lerobot, pretrained-path, launcher, pi05-base]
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

按 DrivingSDK Pi-0.5 的 `test/train_performance.sh` 准备训练时，脚本把权重目录当作 `repo_id` 传入：

```bash
accelerate launch --num_processes=${world_size} $(which lerobot-train) \
  --dataset.repo_id=${dataset_dir} \
  --policy.type=pi05 \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --policy.repo_id=${policy_dir} \
  --steps=1000 --log_freq=${log_interval} --save_freq=200000 --batch_size=${batch_size}
```

在 LeRobot 0.3.4 下按此参数启动不会报错，但不会加载权重目录中的 `pi05-base` 预训练参数，模型将从随机初始化开始训练，性能数字也不可与官方预训练基线直接对比。

## Analysis

- `src/lerobot/configs/train.py` 的 `TrainPipelineConfig.validate()` 只在提供 `--policy.path` 或 `--resume` 时设置 `self.policy.pretrained_path`；`--policy.repo_id` 仅保留为 Hub 仓库标识。
- `src/lerobot/policies/factory.py` 的 `make_policy()` 只有在 `cfg.pretrained_path` 非空时才设置 `pretrained_name_or_path` 并调用 `policy_cls.from_pretrained()`；否则直接 `policy_cls(**kwargs)` 新建随机初始化模型。
- `src/lerobot/scripts/lerobot_train.py` 中 `repo_id` 只出现在 `preprocessor.push_to_hub(...)`、`postprocessor.push_to_hub(...)` 等推送路径。因此 `--policy.push_to_hub=false` 时传 `repo_id` 没有加载权重的作用。

## Change

保留其余训练参数，将权重目录改传给 `--policy.pretrained_path`（本地绝对路径或 Hugging Face 仓库标识均可），不再依赖 `--policy.repo_id`：

```bash
accelerate launch --num_processes=16 $(which lerobot-train) \
  --dataset.repo_id=/path/to/koch_test \
  --policy.type=pi05 \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --policy.pretrained_path=/path/to/pi05-base \
  --steps=1000 --log_freq=20 --save_freq=200000 --batch_size=8 \
  --output_dir=/path/to/outputs/train/run
```

## Verification

- 修改后的训练日志中配置为 `'pretrained_path': '/path/to/pi05-base'`、`'repo_id': None`；模型加载后在 10:32:30 到达 `step:20 ... loss:0.218 ... grdn:1.802`，10:33:37 到达 `step:100 ... loss:0.048 ...`，训练正常推进（本机实测）。
- 结论中的未加载路径来自对 LeRobot 0.3.4 配置与工厂代码的走查；未单独跑一轮 `--policy.repo_id` 从零训练的对照实验。

## Limits

- 仅针对 LeRobot 0.3.4（b954337 + pi05.patch）与 DrivingSDK 随附的 Pi-0.5 训练脚本；其他版本若已将 `repo_id` 映射到预训练加载则无需此改动。
- 使用 `--policy.pretrained_path` 需要权重目录中同时有 `config.json` 与 `model.safetensors`；离线环境还需配合本地 tokenizer 路径。
