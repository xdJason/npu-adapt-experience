---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/breakable-cudagraph-ee1016-avoid
title: Qwen3.8-27B 开 VLLM_USE_BREAKABLE_CUDAGRAPH 致 GDN 回退同步卡死捕获 EE1016，禁用该 env 用普通 FULL_AND_PIECEWISE
summary: A3 上 Qwen3.8-27B（64 层 48 GDN+16 full attention）设 VLLM_USE_BREAKABLE_CUDAGRAPH=1 时镜像缺 causal_conv1d_update_npu Triton 算子回退 PyTorch 每请求同步，卡死 decode-FULL 的 ACL 图捕获，依次 EE1023 Alloc Stream resource failed 与 capture_end NPUGraph.cpp:238 NPU function error 后 Not_Supported EE1016 Stream end capture failed 启动失败；unset 该 env 用普通 FULL_AND_PIECEWISE 加 4 档 [1,2,4,8] 后 mixed 与 decode 图各 4/4 捕获成功 Application startup complete 约 132s 就绪。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [breakable-cudagraph, ee1016, ee1023, causal-conv1d, gdn, acl-graph, vllm-ascend, qwen3-8]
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

- Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`，27.78B dense，64 层 = 48×linear_attention/GDN + 16×full_attention）在 A3（Ascend910_9392）上 TP=2 起 vllm-ascend 0.30.0 推理服务（27.78B bf16 单 die 61GiB 装不下，TP=2 是唯一可行拓扑）。
- 触发条件：`export VLLM_USE_BREAKABLE_CUDAGRAPH=1`（breakable 图，opt-in）叠加 FULL_AND_PIECEWISE。
- 可搜索报错链：`NPU Triton causal_conv1d_update is unavailable`、`EE1023`、`capture_end`、`NPUGraph.cpp:238`、`Not_Supported(EE1016): Stream end capture failed`。

## Analysis

- 日志硬证据因果链：镜像内 `vllm_ascend.ops.triton.mamba.causal_conv1d` 缺 `causal_conv1d_update_npu` → WARNING 回退 PyTorch 实现、每请求同步 → 卡死 decode-FULL 的 ACL 图捕获 → `EE1023 Alloc Stream resource failed` → `capture_end:../torch_npu/csrc/core/npu/NPUGraph.cpp:238 NPU function error` → `Not_Supported(EE1016): Stream end capture failed` → NPUModelRunner init failed。
- 推断边界：根因链中“PyTorch 回退导致捕获失败”是日志 WARNING 的自述因果，未做算子级消融验证。

## Change

```bash
unset VLLM_USE_BREAKABLE_CUDAGRAPH   # 不启用 breakable 图
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}'
```

- 用普通 FULL_AND_PIECEWISE + 4 档（64 层模型每档新建 capture stream，档位多撞流上限，4 档是本环境实测可用集）。其余 TP=2 / gmu0.90 / MNS32 / MNBT4096 / async-scheduling / block-size128 / chunked-prefill。

## Verification

- 原始贡献者实测。改前 fullpiece_break 启动失败（失败日志含 EE1023 + EE1016 完整链）；改后同配置去掉该 env 启动成功：`Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)` 4/4、`(decode, FULL)` 4/4，`Available KV cache memory: 26.84 GiB`，`Application startup complete`，约 132s 就绪。
- 正确性：图 vs eager smoke 输出文档声称逐字一致，但本地无 smoke 原始产物（证据级以启动成功 + 捕获日志为准，精度回归未独立复跑）。

## Limits

- 仅 vllm-ascend 0.30.0-a3 镜像实测；新版若补齐 causal_conv1d_update_npu Triton 算子，breakable 结论可能失效。
- 根因链未做算子级消融；4 档是流上限约束下的妥协，decode batch>8 落回 eager。
- 捕获档位过多致 EE1023 的独立问题（14 档必挂）与 breakable 叠加，本条聚焦 breakable 规避；档位上限另见同目录后续经验。