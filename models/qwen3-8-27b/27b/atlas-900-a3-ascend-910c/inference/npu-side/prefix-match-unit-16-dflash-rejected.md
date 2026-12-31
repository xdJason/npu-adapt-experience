---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/prefix-match-unit-16-dflash-rejected
title: Qwen3.8-27B DFlash/DSpine 启动时 prefix-match-unit 16 被 DFlashSlidingWindowManager 拒绝
summary: A3 上 Qwen3.8-27B W8A8 加 DFlash2/DSpine b16 时传 --prefix-match-unit 16，EngineCore 在 KV cache 初始化阶段报 DFlashSlidingWindowManager 只支持块对齐查找；删除该参数或改为 896 后服务启动并完成 100 条压测。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [prefix-match-unit, dflash, dspine, sliding-window, kv-cache, gdn, vllm-ascend]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: unknown
stack_driver: unknown
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: vLLM 0.35.0rc1 + vllm-ascend (A3 image)
updated: 2026-12-30
---

## Context

- Qwen3.8-27B W8A8（Qwen3_5ForConditionalGeneration，64 层 = 48 层 GDN + 16 层 full attention）在 A3（Ascend 910C）TP=4 上运行，栈为 vLLM 0.35rc1 + vllm-ascend。
- 启用 DFlash2（nums=7）或 DSpine b16（nums=15）投机解码，并传入 `--prefix-match-unit 16`。
- 服务在权重加载之后的 KV cache 初始化阶段启动失败，可直接搜索的报错为：`ValueError: Invalid prefix_match_unit=16; partial cache hits would be disabled because these KV cache managers require block-aligned lookups: DFlashSlidingWindowManager. Got group block sizes=[896, 896, 896, 896, 896].`

## Analysis

- 896 可以被 16 整除，因此不是“粒度不整除”问题。报错来自 manager 的能力检查：`_unsupported_fine_grained_managers` 会列出 `supports_fine_grained_hash_lookup=False` 的 manager，`DFlashSlidingWindowManager` 就是其中之一。
- DFlash 的 draft KV 只保留滑动窗口，窗口之外的块为空；KV 命中判断必须按组块大小对齐，否则会出现“attention 侧有细粒度块、draft 侧却拿不到对应 KV”的错误复用。
- 组块大小 896 来自 GDN/mamba 侧状态粒度；这不是可通过运行时参数绕过的软限制，上游选择在初始化阶段 fail-fast。

## Change

- 删除 `--prefix-match-unit 16`，使用 DFlash 自己的块对齐查找：

```bash
python -m vllm.entrypoints.cli.main serve <MODEL_PATH> \
  --tensor-parallel-size 4 \
  --speculative-config '{"method":"dflash","model":"<DFLASH_MODEL_PATH>","num_speculative_tokens":7}'
```

- 如需显式写出，可改成：

```bash
--prefix-match-unit 896
```

## Verification

- 原始贡献者实测。改前：同一 DFlash 配置加 `--prefix-match-unit 16`，启动时在 EngineCore 的 KV cache 初始化处失败。
- 改后：删除该参数，服务正常启动；100 条串行请求（共享 18912-token 前缀 + 130-token 后缀，输出 100 token，temperature=0）全部完成。
- 观测到的 prefix cache 命中率为 97.8%，与 896 粒度下约 98.5% 的水平接近；投机接受数据与历史同配置一致，说明参数删除没有改变 DFlash 路径。
- 正确性：本次未单独做逐字输出对比，仅以启动成功、请求完成和接受计数交叉验证。

## Limits

- 仅覆盖 vLLM 0.35rc1 + vllm-ascend 的 DFlash/DSpine；v0.36 nightly 的 manager 实现不同，不在本条验证范围。
- 如果后续 manager 增加细粒度查找支持，本条结论需要重新验证。
- 896 是当前 mamba page 粒度的结果；更细的复用不能只靠调参。