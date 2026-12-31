---
type: Experience
kind: fix
id: qwen3-8-27b/27b/atlas-900-a3-ascend-910c/inference/npu-side/sglang-dspine-rgdr-s16
title: SGLang NPU 上 RGDR 只支持 S<=8，四层补丁放宽到 S=16 以运行 DSpine b16
summary: A3 上 Qwen3.8-27B W8A8 + DSpine b16 需要 verify 打包 16 个 draft token，但 sgl-kernel-npu 的 recurrent_gated_delta_rule 只接受 S<=8，decode 图捕获/运行会失败；放宽 host 校验、tiling 拒绝与 UB 预算并重编译 MAX_MTP=16 内核后 S=16 通过数值对拍，服务可完成 100 条压测。
model: qwen3-8-27b
version: 27b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: operator
status: verified
tags: [sglang, dspine, rgdr, recurrent-gated-delta-rule, sgl-kernel-npu, ub-budget, max-mtp, ascendc]
stack_npu: Atlas 900 A3 / Ascend 910C 4 die（TP=4）
stack_os: unknown
stack_python: unknown
stack_cann: "9.2.0"
stack_driver: unknown
stack_torch: unknown
stack_torch_npu: unknown
stack_framework: SGLang main-cann9.2.0-a3 + sgl-kernel-npu (DSpine PR 60888)
updated: 2026-12-30
---

## Context

- 场景：Qwen3.8-27B W8A8（主模型）+ Qwen3.8-27B-DSpine-b16（草稿模型），A3（Ascend 910C）TP=4，容器 `quay.io/ascend/sglang:main-cann9.2.0-a3`，CANN 9.2.0。
- 目标：让 DSpine b16 在 SGLang NPU 上端到端跑通，`--speculative-num-draft-tokens 16`。
- 触发条件：RGDR（`torch.ops.npu.recurrent_gated_delta_rule`）原生约束 S<=8。DSpine 的 verify 需要 S=16；门禁强制 `speculative_num_draft_tokens == 训练 block_size = 16`，不能降级到 8。
- 报错关键字：`RGDR requires ... S <= 8 and nv divisible by nk`；decode graph capture 阶段失败。

## Analysis

- 官方 wheel 的限制不是 Python 层能绕过的：host 校验在 `libsgl_kernel_npu.so`，tiling 拒绝与 UB 预算在 `libcust_opmaster_rt2.0.so`，两者都不在可编辑的 TBE Python 源码里。
- 直接调用 `torch_npu.npu_recurrent_gated_delta_rule` 的 S=8 内核做 8+8 分块会错位：RGDR 的输出槽位与 chunk 内位置强绑定，seed 对齐条件也依赖 S=16；因此不能简单把 b16 拆成两个 b8。
- MTP 8→16 会让 kernel 的 Q/K/V/beta/gama 队列翻倍（约 +19KB），但 vendor opmaster 的 UB 预算仍按 MTP=8 计算；stage 队列基座后移后，tmpBuff（rest≈156KB）溢出 192KB UB，出现 `0x4000000000000000` UB 越界（所有核同 PC）。这是需要第 3 层补丁的原因。

## Change

四层补丁（针对上述容器内的 sgl-kernel-npu wheel；偏移量用 `llvm-objdump` 反汇编确认后修改）：

1. `libsgl_kernel_npu.so`：host 侧 S<=8 校验放宽到 16，ccmp 指令 `#0x7 → #0xf`（偏移 `0x55ab4`）。
2. `libcust_opmaster_rt2.0.so`：tiling 的 `s>8` 拒绝放宽到 `s>16`，`cmp x0, #8 → #16`（偏移 `0x147838`）。
3. `libcust_opmaster_rt2.0.so`：UB 预算公式补 +16384 字节，`add x2, x0, #8 → #1024`（偏移 `0x147edc`），把 rest 从 156544 降到 140160，回到 192KB UB 内。
4. 重编译动态 shape 内核（MAX_MTP=16）并替换 CI 的静态 S=8 内核；vendor cpp 中 `constexpr uint64_t MAX_MTP = 8 → 16`。

重编译关键点（CANN 9.2.0 `asc_op_compile_base`）：

- para_check 中性化：import 前 `check_op_params = lambda *a, **k: (lambda f: f)`，绕过 E80002 对动态维度 -1 的拒绝。
- isolate tiling 失败兜底：子进程不注册 tiling struct 时，手动注入 STRUCT_DEF 48B 与 tiling 头。
- 14 参 ABI：vendor cpp extern C 实际为 14 参（含 `gk`）；OpInfo 传 `None` 会生成 13 参 stub，导致可选输入 NULL 占位不跳过、out 指针读到 NULL。
- 落位：替换 `kernel/ascend910_93/sgl_recurrent_gated_delta_rule/` 下的 `.o`，重写 json 的 binFileName/kernelName/blockDim/sha256，保留 kernelList 名称。

## Verification

- 原始贡献者实测，dies 8-11（TP=4），CANN 9.2.0。
- 单步数值对拍（vs fp32 torch 参考，含 per-token state 池逐行比对）：S=16 动态内核 out rel 0.28%、work max abs 0.16%，PASS；S=8 控制组 out rel 0.41%、work max abs 0.16%，PASS。控制实验 MAX_MTP=8 动态内核 + S=8 也 PASS，说明编译 harness 没有问题，UB 预算才是缺口。
- 50 步链式递归（新内核 vs 老 CI 内核，逐点对比）：s1=0.35%、s25=0.72%、s50=1.20%，max rel 1.78%，final state abs diff 1.7126；两内核 50 步行为逐点完全一致，补丁栈零数值退化；1.8% 是有界 bf16 状态往返累积，不是发散。
- 服务：DSpine b16 + full 图模式，19K 前缀 + 100 token，100 条请求完成；accept len 4.00、accept rate 0.199；S=16 请求输出正常。
- 正确性：kernel 侧有 fp32 对拍和链式对比；服务侧未做逐字输出对比，但 full 图模式下同栈输出正常。

## Limits

- 二进制偏移量只对 `quay.io/ascend/sglang:main-cann9.2.0-a3` 这个 wheel 有效；换镜像/版本必须重新反汇编确认，不能直接照搬地址。
- 这是运行时补丁，容器重建后需要重放；上游 sgl-kernel-npu 需要正式支持 RGDR MAX_MTP=16，才能去掉补丁。
- 仅 S=16 的 DSpine b16；其他 S 值/模型未验证。
- breakable 图模式与 DSpine verify 不兼容（输出全零），只能用 full 图模式，见 `sglang-breakable-graph-corrupts-dspine.md`。
- T=1 采样验证无法复现，当前仅支持 greedy verify，见 `sglang-dspine-b16-net-gain.md`。