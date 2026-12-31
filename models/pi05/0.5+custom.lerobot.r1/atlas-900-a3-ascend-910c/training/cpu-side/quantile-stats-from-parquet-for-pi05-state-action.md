---
type: Experience
kind: optimization
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/training/cpu-side/quantile-stats-from-parquet-for-pi05-state-action
title: π0.5 训练前 quantile 统计约 62 分钟：仅从 parquet 计算 state/action 分位数
summary: 官方 augment_dataset_quantile_stats.py 串行处理 80 个 episode 并解码视频统计全部特征，34,054 帧耗时 62 分 14 秒；π0.5 图像归一化为 IDENTITY，仅 state/action 使用 QUANTILES。改用官方统计函数直接从 parquet 计算这两项，实测 0.711 秒，结果与完整脚本的最大绝对差为 0。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: data
status: verified
tags: [quantile, data-preparation, startup, lerobot, parquet]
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

π0.5 训练使用 `koch_test` 数据集（v3.0，80 个 episode、34,054 帧）。官方数据准备流程在训练前运行：

```bash
python src/lerobot/datasets/v30/augment_dataset_quantile_stats.py \
  --repo-id=<KOCH_TEST_DIR> --overwrite
```

脚本从 09:50:13 开始，为 80 个 episode 计算 quantile 统计，进度条达到 `80/80 [1:02:14<00:00, 43.80s/it]`，整个训练启动被阻塞约 1 小时。π0.5 默认归一化映射在 `PI05Config.normalization_mapping` 中为 `VISUAL: IDENTITY`、`STATE: QUANTILES`、`ACTION: QUANTILES`。

## Analysis

- 官方脚本通过 `LeRobotDataset` 逐 episode 加载全部特征，会解码两个相机视频（`observation.images.laptop`、`observation.images.phone`）以计算图像像素 quantile，同时异步计算 state/action。
- 本模型的图像输入采用 IDENTITY，训练归一化只读取 `observation.state` 和 `action` 的 quantile；这两列与 `episode_index` 已全部存于 `data/chunk-000/file-000.parquet`，无需视频解码。
- 实测直接读取该 parquet 并用官方 `get_feature_stats(axis=0)`、`aggregate_stats` 计算 80 个 episode 的 state/action 统计耗时 0.711 s（含读取），与官方完整脚本的 62 分 14 秒相比是同一份数据、同一组特征的量化依据。

## Change

先备份原 `meta/stats.json`。保留原 `stats.json` 的其它字段，只替换 state/action 的统计（使用与官方脚本相同的函数与算法）：

```python
import json, numpy as np, pyarrow.parquet as pq
from pathlib import Path
from lerobot.datasets.compute_stats import get_feature_stats, aggregate_stats

root = Path("/path/to/KOCH_TEST_DIR")
t = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pydict()
eps = np.asarray(t["episode_index"])
states = np.asarray(t["observation.state"], dtype=np.float32)
actions = np.asarray(t["action"], dtype=np.float32)

ep_stats = []
for ep in np.unique(eps):
    m = eps == ep
    ep_stats.append({
        k: get_feature_stats(arr, axis=0, keepdims=False)
        for k, arr in (("action", actions[m]), ("observation.state", states[m]))
    })
agg = aggregate_stats(ep_stats)

stats = json.load(open(root / "meta/stats.json"))
for k in ("action", "observation.state"):
    for kk, vv in agg[k].items():
        stats[k][kk] = np.asarray(vv).reshape(-1).tolist()
(root / "meta/stats.json").write_text(json.dumps(stats), encoding="utf-8")
```

随后即可启动训练；完整的官方统计脚本在后台继续运行，结束后覆盖为包含图像 quantile 的全量 `stats.json`。

## Verification

- 耗时：官方脚本进度条 `80/80 [1:02:14<00:00, 43.80s/it]`（09:50:13 开始，10:52:28 写入完成）；直接 parquet 计算在本机容器 venv 内实测 `0.711 s`（同一 34,054 行、80 episode、state/action 两个特征）。
- 正确性回归：官方脚本 10:52:28 写出的全量 `stats.json` 与本方法写出的 state/action 统计逐字段比较，`action` 与 `observation.state` 的 min/max/mean/std/count/q01/q10/q50/q90/q99 全部一致，最大绝对差 `0.0`。
- 训练侧：使用快速统计启动的 π0.5 训练从 10:30:11 运行到 10:46:37，完成 1000 步，最终 loss 0.021，并正常保存 checkpoint。证据为本机实测日志与 `stats.json` 对照。

## Limits

- 仅适用于图像归一化为 IDENTITY、只需 state/action quantile 的 π0.5 配置；若模型或命令需要图像统计，必须运行完整脚本。
- 示例假设数据位于单个 parquet 文件；更大数据集需按 `data/chunk-*/file-*.parquet` 遍历并拼接后聚合。
- 官方完整脚本在本地路径写完后还会触发 `push_to_hub` 报错；本优化本身不依赖该推送。
