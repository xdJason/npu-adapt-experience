---
type: Experience
kind: fix
id: qwen3-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/draft-model-init-aclgraph-order
title: Qwen3-4B draft_model 投机初始化崩溃 'function' object has no attribute update_draft_model_metadata，hasattr 保护绕过
summary: A3 上 Qwen3-4B 加 Qwen3-0.6B 草稿以 --speculative-config method=draft_model 启动（k=4/k=1 均 100% 复现）报 RuntimeError NPUModelRunner init failed 'function' object has no attribute 'update_draft_model_metadata'；根因 llm_base_proposer.py:686 在 self._runnable 被赋值为 ACLGraphWrapper 之前调用其接口，此时 _runnable 仍是普通函数对象，相邻 set_update_stream(:655) 已有 hasattr 保护属实现遗漏；对 update_draft_model_metadata/set_attn_backend 两处加 hasattr 保护后初始化通过 /health 200，但推理期仍每请求 500（FIA 561103 独立问题）。
model: qwen3-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [speculative-decoding, draft-model, aclgraph, hasattr, init-crash, vllm-ascend, qwen3]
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

- Qwen3-4B + Qwen3-0.6B 草稿模型在 A3（Ascend910_9391，TP=2）以 vllm-ascend 0.30.0 起投机推理服务。
- 触发条件：`--speculative-config method=draft_model`（k=4 与 k=1 均 100% 复现）。失败阶段为引擎初始化，未进入推理。可搜索报错：`NPUModelRunner init failed`、`'function' object has no attribute 'update_draft_model_metadata'`。

## Analysis

- `vllm_ascend/spec_decode/llm_base_proposer.py:686` 在 `use_updatable_graph(att_backend)` 为真时调用 `self._runnable.update_draft_model_metadata(...)` 与 `set_attn_backend(...)`；但把 `self._runnable` 赋值为 `ACLGraphWrapper(...)` 的语句在此之前尚未生效，此分支下 `_runnable` 仍是普通方法/函数对象，故无该属性。
- 旁证：同文件相邻调用 `set_update_stream`（:655 附近）已用 `hasattr()` 保护 → 此处缺同类保护属实现遗漏，非设计意图。
- 上游 main 该文件已重写至 worker/v2，0.30.x 发布用户仍会命中。

## Change

- 最小防御补丁（对两处调用加 hasattr 保护）：

```python
if hasattr(self._runnable, "update_draft_model_metadata"):
    self._runnable.update_draft_model_metadata(update_params)
if hasattr(self._runnable, "set_attn_backend"):
    self._runnable.set_attn_backend(att_backend)
```

## Verification

- 原始贡献者实测。补丁后初始化通过、服务启动（/health 200），这是唯一 init 期阻塞；补丁已回滚并 import 校验通过。
- 正确性：本条只解决初始化崩溃；未改权重精度。

## Limits

- 仅解初始化，draft 路径整体仍不可用：推理期每请求 500 `aclnnFusedInferAttentionScoreV3 failed, error code is 561103`（独立问题，缺算子级日志未单独提交上游）。
- 0.32 V2 默认路径无此代码、V1 路径 :685 仍未加保护；实例已释放无法复验。
- 上游已记录于 vllm-ascend issue 23201（https://github.com/vllm-project/vllm-ascend/issues/23201 ）。