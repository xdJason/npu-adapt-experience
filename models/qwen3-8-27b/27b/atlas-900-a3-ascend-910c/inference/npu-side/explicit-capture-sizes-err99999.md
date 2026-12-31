---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/explicit-capture-sizes-err99999
title: Qwen3.8-27B v0.34.0rc1-a3 上显式 cudagraph_capture_sizes 导致 serve 启动 ERR99999
summary: 从需要显式捕获列表的旧版本迁移到 v0.34.0rc1-a3 时，继续传 cudagraph_capture_sizes 会让 serve 启动阶段报 ERR99999；删除该字段、使用默认捕获档位后服务正常启动。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: launcher
status: verified
tags: [cudagraph, capture-sizes, err99999, launcher, version-compatibility, vllm-ascend]
stack_npu: Atlas 900 A3 / Ascend 910C 双卡 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: 9.3.0.P257
stack_driver: 26.1.1.1
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: vLLM 0.34.0 + vllm-ascend 0.34.0rc1 (A3 image)
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8，A3（Ascend 910C）TP=4，vLLM 0.34.0rc1-a3。
- 从 v0.30/v0.32 迁移过来，保留了 `--compilation-config` 里的 `cudagraph_capture_sizes` 列表（例如 `[1,2,3,4]` 或 `[4,8,12,16]`）。
- 服务在启动阶段失败，错误关键字 `ERR99999`；不是模型加载错误，也不是 OOM。

## Analysis

- v0.34.0rc1-a3 的图捕获路径已经按 `cudagraph_mode` 自动生成档位；显式列表在捕获阶段与内部档位推导冲突，触发驱动/运行时错误 ERR99999。
- 旧版本（v0.30/v0.32）在缺少显式列表时会推导出不可用档位，因此当时需要手工列表；这是一个版本行为反转，不能把旧配置直接带过来。
- 同一时期该构建上，DSpine/DFlash 的图模式也出现过类似的“显式列表不可用”现象；最小修复就是删掉显式字段，让引擎自己推导。

## Change

```bash
# v0.34.0rc1-a3：删除 cudagraph_capture_sizes
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'

# 不要沿用旧版本的显式列表：
# --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4]}'
```

## Verification

- 原始贡献者实测，A3 TP4，v0.34.0rc1-a3。
- 改前：保留旧版显式 `cudagraph_capture_sizes`，serve 启动阶段报 ERR99999，服务不可用。
- 改后：删除该字段，使用默认捕获档位，服务正常启动；14K 输入、conc1 的服务可完成压测。
- 该修复是“规避而非根因修复”：根因在 v0.34 的捕获档位推导；在不能改上游的情况下，删除显式字段是已验证的最小可用配置。
- 正确性：本次未单独做逐字输出对比；服务启动与请求完成。

## Limits

- 仅 v0.34.0rc1-a3、A3、Qwen3.8-27B 实测；v0.30/v0.32 可能仍需要显式列表，不能把本条结论反向套用。
- 如果未来版本恢复了显式列表或改变了捕获档位推导，需要重新回归。
- 本条目只解决启动失败；若默认推导出的档位覆盖不足，需要另做性能验证，不要直接照搬旧列表。