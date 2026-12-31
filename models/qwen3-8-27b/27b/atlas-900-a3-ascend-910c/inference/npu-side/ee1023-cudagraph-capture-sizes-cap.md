---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/ee1023-cudagraph-capture-sizes-cap
title: Qwen3.8-27B 64 层 FULL_AND_PIECEWISE 多档捕获撞流上限 EE1023，捕获档位降到 4 档启动
summary: A3 上 Qwen3.8-27B（64 层 48 GDN+16 full attention）在 FULL_AND_PIECEWISE 下每档捕获要新建 capture stream（mixed+decode 两套图），档位越多流消耗越大撞驱动流上限 EE1023 Too many streams are created，14 档必挂；把 cudagraph_capture_sizes 降到 4 档 [1,2,4,8] 后 mixed 与 decode 图各 4/4 捕获成功、约 132s 就绪，4 档是流上限约束下的妥协 decode batch>8 落回 eager。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [ee1023, cudagraph, capture-sizes, stream-resource, gdn, vllm-ascend, qwen3-8]
stack_npu: Atlas 900 A3 / Ascend 910C 8 卡双 die（Ascend910_9392，TP=2）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0
updated: 2026-12-30
---

## Context

- Qwen3.8-27B（64 层 = 48×linear_attention/GDN + 16×full_attention）在 A3（Ascend910_9392）TP=2 起 vllm-ascend 0.30.0 推理服务，启用 FULL_AND_PIECEWISE 图捕获。
- 触发条件：默认多档（14 档）cudagraph_capture_sizes。启动即崩，可搜索报错：`EE1023`、`Too many streams are created`。

## Analysis

- 64 层混合模型在 FULL_AND_PIECEWISE 下每档捕获都要新建 capture stream（mixed + decode 两套图），档位越多流消耗越大，撞驱动流上限。
- 与 Qwen3-4B 的 19 档 EE1023 同属流配额问题，但本模型层数多、每档流消耗更大，可用档位上限更低（4 档）。

## Change

```bash
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}'
```

- 从 14 档降到 4 档。其余 TP=2 / gmu0.90 / MNS32 / MNBT4096 / async-scheduling / chunked-prefill。

## Verification

- 原始贡献者实测。改前 14 档（v1）启动失败（贡献者记录）；改后 4 档日志 `Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)` 4/4、`(decode, FULL)` 4/4，`Available KV cache memory: 26.84 GiB`，`Application startup complete`，约 132s 就绪。
- 正确性：图 vs eager smoke 输出文档声称逐字一致，本地无 smoke 原始产物（证据级以启动成功 + 捕获日志为准）。

## Limits

- 4 档是流上限约束下的妥协：decode batch>8 落回 eager，rate≥4 时 P99 反被 eager 反超。
- 6 档中间试验（第 5 档挂）仅文档转述，原始日志未保留；本地非 breakable 失败日志缺，失败链见 breakable 变体日志（亦含 EE1023）。
- 仅 A3 + 该 64 层模型 + v0.30.0 实测；与 breakable 叠加问题见 `breakable-cudagraph-ee1016-avoid.md`。