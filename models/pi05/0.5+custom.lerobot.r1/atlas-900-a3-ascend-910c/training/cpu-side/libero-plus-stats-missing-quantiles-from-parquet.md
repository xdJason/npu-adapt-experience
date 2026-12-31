---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/training/cpu-side/libero-plus-stats-missing-quantiles-from-parquet
title: LIBERO-Plus 数据集 stats.json 缺 quantile：从 parquet 补齐 π0.5 所需的 state/action 分位数
summary: lerobot/libero_plus 下载后的 meta/stats.json 只有 count/max/mean/std，缺少 π0.5 的 STATE/ACTION QUANTILES 归一化所需 q01–q99；官方补统计脚本需解码 2.24M 帧视频。改用官方 get_feature_stats/aggregate_stats 仅从 parquet 计算 state/action 并写回，247.6 秒完成，单卡 2 步冒烟通过并启动 8 卡训练。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: data
status: verified
tags: [quantile, libero-plus, data-preparation, lerobot, parquet]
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

使用 LeRobot 0.3.4 + π0.5 训练 LIBERO-Plus 数据 `lerobot/libero_plus`（v3.0，14,347 episodes、2,238,036 frames、40 tasks、20 fps；2 路 256×256 视频相机 `observation.images.front`/`observation.images.wrist`，state[8]、action[7]）。

下载后的 `meta/stats.json` 对 state/action 只包含 `count/max/mean/std`，没有 `q01/q10/q50/q90/q99`。π0.5 默认归一化映射为 `VISUAL: IDENTITY`、`STATE: QUANTILES`、`ACTION: QUANTILES`，训练需要 state/action 的分位数。官方 `augment_dataset_quantile_stats.py` 会通过 `LeRobotDataset` 逐 episode 读取全部特征并解码视频来计算图像 quantile；本数据有 2.24M 帧，不希望在数据准备阶段等待全量视频解码。

## Analysis

- 该数据集的 state/action 已存于 `data/chunk-000/file-000.parquet`、`file-001.parquet` 两列中，直接读取 parquet 不需要解码视频。
- 官方脚本计算 state/action 时使用 `get_feature_stats(arr, axis=0)` 按 episode 统计，再用 `aggregate_stats` 聚合；只要复用这两个函数，就可以不依赖视频解码而得到同一口径的 quantile 字段。
- LIBERO-Plus 数据分两个 parquet 文件（1,168,979 行 + 1,069,057 行），需要遍历 `data/**/*.parquet` 拼接后再按 episode 聚合，不能只读取单个文件。

## Change

先备份原 `meta/stats.json`，然后按多 parquet 文件读取、逐 episode 计算、聚合，只更新 `action` 与 `observation.state`，保留其它字段：

```python
import json, numpy as np, pyarrow.parquet as pq
from pathlib import Path
from lerobot.datasets.compute_stats import get_feature_stats, aggregate_stats

root = Path("/path/to/LIBERO_PLUS_DIR")
eps_l, state_l, action_l = [], [], []
for f in sorted((root / "data").rglob("*.parquet")):
    p = pq.read_table(f, columns=["episode_index", "observation.state", "action"]).to_pydict()
    eps_l.append(np.asarray(p["episode_index"]))
    state_l.append(np.asarray(p["observation.state"], dtype=np.float32))
    action_l.append(np.asarray(p["action"], dtype=np.float32))
eps = np.concatenate(eps_l)
states = np.concatenate(state_l)
actions = np.concatenate(action_l)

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
    stats[k] = {kk: np.asarray(vv).reshape(-1).tolist() for kk, vv in agg[k].items()}
(root / "meta/stats.json").write_text(json.dumps(stats), encoding="utf-8")
```

随后直接用 LeRobot 0.3.4 的 π0.5 训练入口加载该数据目录即可。

## Verification

- 实际运行日志 `libero_plus_quantiles.log`：2 个 parquet 文件、2,238,036 行，state `(2238036, 8)`、action `(2238036, 7)`、14,347 个 episode；耗时 **247.591 s**（含读取与逐 episode 聚合）。
- 写回后 `stats.json` 的 `action` 与 `observation.state` 均包含 `count/max/mean/min/q01/q10/q50/q90/q99/std`；例如 action 的 q01/q99 为 `[-0.5297, -0.6014, -0.7943, -0.0733, -0.1154, -0.118, -1.0]` / `[0.7109, 0.7346, 0.8143, 0.0818, 0.1384, 0.1074, 0.9215]`。
- 训练侧：LeRobot 0.3.4 + π05 补丁单进程冒烟（batch 2、2 steps）通过，step1 loss 1.085、step2 loss 0.701；随后 8 卡（world_size=16、每进程 batch 6、global batch 96、BF16、10,000 steps）训练正常启动，截至 14:12 已超过 step 1000，loss 约 0.142、grad norm 0.636，无 NaN/OOM。证据为本机实测日志。

## Limits

- 仅验证了 LIBERO-Plus v3.0（2 路 256×256 相机 + state[8] + action[7]）且图像归一化为 IDENTITY、只需 state/action quantile 的 π0.5 配置；未验证图像 quantile 的需求。
- 没有在 LIBERO-Plus 上运行官方全量 `augment_dataset_quantile_stats.py` 做耗时/数值对照（该方法在 koch_test 上已有对照）；因此不声称与官方全量结果逐字段一致。
- 247.6 s 包含在本机 CPU/容器环境下读取两个 parquet 与 14,347 个 episode 的聚合，不同 CPU/数据分片下耗时不同。
- 写回前应备份原始 `meta/stats.json`。
