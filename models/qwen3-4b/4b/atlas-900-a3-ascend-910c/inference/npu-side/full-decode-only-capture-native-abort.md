---
type: Experience
kind: fix
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/full-decode-only-capture-native-abort
title: Qwen3-4B FULL_DECODE_ONLY 加 MNS 派生捕获尺寸在 graph capture 阶段 native abort，换回 FULL_AND_PIECEWISE 固定 9 档
summary: A3 单并发寻优中 Qwen3-4B 用 cudagraph_mode=FULL_DECODE_ONLY 加 max-num-seqs 派生捕获尺寸 [1,2,3,...,41,48] 时引擎在 graph capture 阶段 native abort 无 Python 栈，日志止于 Saved compiled graph to cache 之后基线反复起不来；同 netns 单变量 A/B 换回现役 FULL_AND_PIECEWISE 加固定 9 档 [1,2,4,8,12,16,24,32,48] 后 init engine took 26.69s 且 Application startup complete，A 组两次必现 B 组后续 12 次实测全有效；根因未闭环但规避已验证。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [full-decode-only, cudagraph, native-abort, capture-sizes, vllm-ascend, qwen3]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9391，TP=2）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.1"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + vLLM 0.30.0+empty
updated: 2026-12-30
---

## Context

- Qwen3-4B（BF16）在 A3 单卡双 die（Ascend910_9391，TP=2，私有 netns）做单并发时延寻优，需先让基线 vllm 服务起得来。
- 触发条件：`cudagraph_mode=FULL_DECODE_ONLY` 搭配由 max-num-seqs 派生的捕获尺寸（如 [1,2,3,...,41,48]）。
- 现象：引擎完成权重加载与编译后，在 graph capture 阶段进程死亡，**无 Python traceback**（native abort），日志止于 `Saved compiled graph to cache` 之后，基线反复起不来。

## Analysis

- 事实：同 netns 单变量 A/B，A 组（FULL_DECODE_ONLY + 派生尺寸）两次必现崩溃；B 组（FULL_AND_PIECEWISE + 固定 9 档）启动成功。netns 方案本身无问题（B 组同 netns 成功）。
- 推断（未闭环）：本机 vllm-ascend 0.30.0 组合下 FULL_DECODE_ONLY 与 MNS 派生捕获尺寸在 capture 期触发 native 崩溃；上游未定位，无算子级日志。
- 已排除：netns/端口冲突（B 组同环境成功）、权重损坏（B 组正常加载）。

## Change

- 恢复现役编译配置（不动其它参数）：

```bash
--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48]}'
```

- 取舍：先用“现役可用值 + 固定捕获尺寸”跑通，再考虑优化；不照搬理论推荐的 FULL_DECODE_ONLY。

## Verification

- 原始贡献者实测，证据闸三条件齐备：① 带现值必现（A 组两次复现）② 规避后消失（B 组启动成功）③ 时间线重叠（同 netns 同窗口）。
- B 组日志 `init engine (profile, create kv cache, warmup model) took 26.69 s` + `Application startup complete`，服务正常监听；后续 12 次 PSO 实测全部有效。
- 正确性：未改权重精度；本条只解决启动阻塞，性能优化另见同目录 optimization 经验。

## Limits

- 根因未闭环，仅规避已验证；FULL_DECODE_ONLY 配合规固定尺寸是否仍崩未复测（batch21 g1 已设计、结果不在本地）。
- 该单并发实例已释放，无法复验；换版本可能复现或消失。仅 A3/Ascend910_9391 + vllm-ascend 0.30.0 实测。
- 与 19 档流配额崩溃（`ee1023-graph-capture-stream-quota.md`）是不同根因：本条是模式+派生尺寸 native abort，那条是档位过多流耗尽。