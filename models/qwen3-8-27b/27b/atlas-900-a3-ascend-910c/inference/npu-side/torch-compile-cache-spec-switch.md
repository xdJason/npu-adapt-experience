---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/torch-compile-cache-spec-switch
title: 切换投机配置后 torch.compile 缓存 stale，服务报 too many values to unpack (expected 72)
summary: vLLM 0.36 nightly 上在 BASE 与 DSpine 投机配置之间切换后，直接重启服务会因 torch.compile 缓存 stale 报 too many values to unpack (expected 72)；删除 $HOME/.cache/vllm/torch_compile_cache 后服务正常启动。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: environment
status: verified
tags: [torch-compile, cache, speculative-decoding, nightly, startup, vllm, environment]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: unknown
stack_driver: unknown
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: vLLM 0.36 nightly + vllm-ascend nightly (A3 image)
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C）TP=4，vLLM 0.36 nightly + vllm-ascend nightly。
- 操作：在同一服务目录/缓存下，从 BASE 配置切换到 DSpine 投机配置（或反向切换），然后直接重启服务。
- 报错关键字：`too many values to unpack (expected 72)`，服务在启动/编译阶段失败。

## Analysis

- torch.compile 会按模型/图签名生成缓存；切换投机配置后，图的结构和返回签名发生变化，但缓存仍按旧签名命中。
- 结果是在反序列化/解包编译产物时出现 `expected 72` 这类签名不匹配，而不是模型权重问题。
- 该问题在 nightly 栈上出现；v0.34.0rc1 栈未见同类报告。因此它更像编译缓存与投机配置的交叉问题，而不是通用启动 bug。

## Change

```bash
rm -rf "$HOME/.cache/vllm/torch_compile_cache"
```

- 在切换投机配置（BASE ↔ DSpine / MTP）之前清理该缓存，再启动服务。
- 如果服务以 root 运行，路径是 `/root/.cache/vllm/torch_compile_cache`；使用 `$HOME` 更通用。

## Verification

- 原始贡献者实测，v0.36 nightly，A3 TP4。
- 改前：切换配置后直接重启，服务报 `too many values to unpack (expected 72)`，启动失败。
- 改后：删除 `$HOME/.cache/vllm/torch_compile_cache`，同样配置启动成功。
- 正确性：本条是编译缓存清理，不改变模型计算；服务启动后完成压测，未单独做输出对比。

## Limits

- 仅 v0.36 nightly 栈观察到；v0.34.0rc1 未复现。
- 删除缓存会触发一次完整的图编译，启动时间会变长；不要在每次普通重启时无条件删除。
- 如果后续版本按配置隔离编译缓存，该规避可能不再需要。