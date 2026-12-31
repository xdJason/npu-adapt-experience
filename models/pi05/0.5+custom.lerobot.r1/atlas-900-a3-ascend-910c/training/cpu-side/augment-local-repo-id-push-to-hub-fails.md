---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/training/cpu-side/augment-local-repo-id-push-to-hub-fails
title: 本地数据集运行 quantile 增广脚本在写完统计后报 HFValidationError
summary: augment_dataset_quantile_stats.py 在 write_stats 之后无条件调用 dataset.push_to_hub()；repo-id 为本地目录路径时 push 报 HFValidationError，但 stats.json 已完整写入。本地训练可在核对文件时间与 quantile 字段后忽略该写后错误，或绕过脚本直接计算所需统计。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: data
status: verified
tags: [quantile, huggingface-hub, local-dataset, lerobot]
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

离线环境下对本地数据集目录运行官方 quantile 统计脚本（`--repo-id` 直接传绝对路径）：

```bash
python src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
  --repo-id=/path/to/koch_test --overwrite
```

脚本完成 80 个 episode 的统计并输出 `Successfully updated dataset with quantile statistics` 后，进程以非零状态退出：

```text
File ".../src/lerobot/datasets/v30/augment_dataset_quantile_stats.py", line 214, in augment_dataset_with_quantile_stats
  dataset.push_to_hub()
...
huggingface_hub.errors.HFValidationError:
Repo id must be in the form 'repo_name' or 'namespace/repo_name': '/path/to/koch_test'. Use `repo_type` argument if needed.
```

## Analysis

- `augment_dataset_with_quantile_stats()` 的顺序是：`dataset.meta.stats = new_stats` → `write_stats(new_stats, dataset.meta.root)` → `dataset.push_to_hub()` → 删除/创建 Hub tag。脚本没有针对本地目录的 `push_to_hub` 开关。
- `repo_id` 在此脚本中既被用作本地 `LeRobotDataset` 的标识，又被 `push_to_hub()` 当作 Hugging Face 仓库名校验；绝对路径不满足 `repo_name` 或 `namespace/repo_name` 格式，必然触发 `HFValidationError`。
- 该异常发生在统计文件写入之后：本次 `meta/stats.json` 于 10:52:28 更新为 12,901 字节，包含 `q01/q10/q50/q90/q99` 等完整字段；与快速计算的 state/action 统计逐字段对比最大绝对差为 0。因此这不是统计数据丢失或损坏，而是写后上传步骤失败。

## Change

本轮采用不改官方脚本的规避方式：

- 本地训练前先确认 `meta/stats.json` 的修改时间晚于脚本启动，且 state/action/图像特征都包含 `q01/q10/q50/q90/q99`，再继续训练或复用统计；把该 `HFValidationError` 视为统计写入完成后的上传失败。
- 另一种做法是绕过该脚本，用 `get_feature_stats`/`aggregate_stats` 直接从 parquet 计算所需 state/action 分位数，从源头避免 `push_to_hub`。
- 若要保留脚本并让本地运行返回 0，可在 `write_stats(...)` 之后对 `Path(repo_id).exists()` 的本地路径记录日志并跳过 `push_to_hub` 与 tag 操作；本轮未修改该脚本，这一改动未做端到端复跑。

## Verification

- 观察到 `Successfully updated dataset with quantile statistics` 日志后 `stats.json` 已更新为含全部 quantile 字段的全量统计；此后的 traceback 仅来自 `push_to_hub` 的 repo 名校验。
- 将全量统计与写前备份对比：`action` 与 `observation.state` 的所有统计键完全一致，max abs diff 为 0；图像特征也包含 `q01`–`q99`。随后 π0.5 训练正常完成 1000 步（loss 0.021）并保存 checkpoint。

## Limits

- 仅验证本地目录路径、离线环境下的该脚本；未验证配置了有效 Hub 仓库名时的上传路径。
- 仅在确认 `stats.json` 已先写入且字段完整时可以忽略该非零退出；若写入本身失败或数据集为只读，不能按此处理。
- 未修改并复跑官方脚本以跳过推送；需要命令成功退出码的场景应做该补丁或使用直接计算方案。
