---
type: Experience
kind: fix
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/gdn-op-repack-507015-asc-opc
title: Qwen3.5-4B GDN 算子 objcopy 重命名加 ld.lld -r 合并致 507015 aicore 异常，改官方 asc_opc 打包逐位一致
summary: A3 arch22 上自编译 Qwen3.5-4B 的 ChunkGatedDeltaRuleFwd 算子用 objcopy 重命名加 ld.lld -r 合并（非真链接：.ascend.meta 4→2 按名合并、tiling 节残留、COMDAT 未消解）装载后 507015 The aicore execution is abnormal / HTTP 500；改走官方 asc_opc 打包（TBE .py 入口加 operator.json 带 attrs/bin_filename 加 --soc_version=Ascend910_9391 加 --tiling_key=1,2）后产物 785272B vs 厂商 785224B 节结构一致、实例 84s 正常启动、160 token 逐位相同最大 logprob 偏差 0.000、重复构建同 sha256、回滚逐位还原。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [gdn, chunk-gated-delta-rule, asc-opc, 507015, aicore, operator-build, fla-npu, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C（Ascend910_9391，arch22）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.0"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0 + fla_npu 26.9.1
updated: 2026-12-30
---

## Context

- 为改 Qwen3.5-4B 的 GDN 算子 `ChunkGatedDeltaRuleFwd`（fla_npu 26.9.1 / A3 arch22），需自编译并替换厂商 `.o`。
- 触发条件：自编译 `.o` 用 objcopy 重命名符号 + `ld.lld -r` 合并多入口后装载。运行报 `507015 The aicore execution is abnormal` / HTTP 500。

## Analysis

- objcopy 重命名 + `ld.lld -r` 不是真链接：`.ascend.meta` 4→2 被按名合并、tiling 节残留、COMDAT 未消解 → loader 校验/执行异常。
- 失败路径还包括：裸 ccec 编译只有 2 入口无 `_<key>` 后缀 loader 找不到；`__attribute__((alias))` 造多入口因 `__global__` 被编译器重命名 alias 解析失败。
- 官方打包按 tiling key 各编一次再合并，符号/节结构/loader sha256 校验一致。

## Change

- 改走官方 `asc_opc` 打包（TBE 的 .py 入口，operator.json 必带 attrs/bin_filename）：

```bash
asc_opc <TBE算子.py> --input_param=operator.json \
  --main_func=chunk_gated_delta_rule_fwd --bin_filename=ChunkGatedDeltaRuleFwd_<hash> \
  --output=<目录> --soc_version=Ascend910_9391 \
  --impl_mode=high_performance --core_type=AiCore --op_mode=dynamic \
  --tiling_key=1,2 --simplified_key_mode=0 \
  --optional_input_mode=gen_placeholder --optional_output_mode=gen_placeholder
```

- 关键坑：op_path 必须是 TBE 的 .py（传 .cpp 静默 EXIT=1）；--soc_version 不能用 Ascend910_93（缺 platform_config ini 段错误），须 9391/9392；编译需 `-x cce` 进 CCE 语言模式（否则 `__global__` 报 unknown type）。

## Verification

- 原始贡献者实测。产物 785,272B vs 厂商 785,224B（差 48 字节/0.006%），4 入口+4 值符号对齐，`.ascend.meta`=4、tiling 残留=0、总节数=16 一致。
- 实例 84s 正常启动无 aicore 异常；**160 token 逐位相同，最大 logprob 偏差 0.000**；重复构建同一 sha256；回滚逐位还原零偏差。

## Limits

- A3 arch22 / fla_npu 26.9.1 / CANN 9.2.0 实测；本模型用 bf16 权重+fp32 state 变体（mamba_ssm_dtype=float32）。
- 该改动本身性能零收益，价值是打通可逐位验证的改算子通道（为后续算子优化提供正确性基线）。