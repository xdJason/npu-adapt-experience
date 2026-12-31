---
type: Experience
kind: optimization
id: qwen3-5-4b/4b/atlas-900-a3-ascend-910c/inference/npu-side/mixed-step-piecewise-cudagraph-73ms-spike
title: Qwen3.5-4B 混合 prefill-decode 步裸跑 eager 致 P99 ITL 72.7ms 尖峰，FULL_AND_PIECEWISE 进图消除
summary: A3 单卡双 die 上 Qwen3.5-4B（GDN 混合注意力）在线服务 P99 ITL 72.7ms 而 mean 仅 11.85ms；根因是请求 cudagraph_mode=FULL 被 AscendGDNFusedAttentionBackend 降级为 FULL_DECODE_ONLY=(FULL,NONE)，混合步裸跑 eager 每步多付约 73ms 主机发射开销；直接请求 FULL_AND_PIECEWISE 并显式列 16 个 splitting_ops 使混合步进 piecewise 图，开环 500in/10out 下 rate6 P99 E2E 314.4→241.0ms(-23.4%)、rate8 383.4→260.3ms(-32.1%)、P99 ITL 72.7→45~49ms，真实文本 A/B 8/8 输出一致。
model: qwen3-5-4b
version: 4b
target: atlas-900-a3-ascend-910c
stage: inference
side: npu-side
category: performance
status: verified
tags: [cudagraph, piecewise, splitting-ops, gdn, hybrid-attention, tail-latency, vllm-ascend, qwen3-5]
stack_npu: Atlas 900 A3 / Ascend 910C 单卡双 die（Ascend910_9392）
stack_os: unknown
stack_python: "3.12.16"
stack_cann: "9.2.0"
stack_driver: "25.2.1"
stack_torch: "2.10.0+cpu"
stack_torch_npu: "2.10.0.post7"
stack_framework: vllm-ascend 0.30.0rc2 + vLLM 0.30.0+empty + triton 3.6.0
updated: 2026-12-30
---

## Context

- Qwen3.5-4B（混合注意力 + Mamba/GDN，24 层线性注意力）在 A3 单卡双 die 上以 vLLM 在线服务，目标 500 token 输入 / 10 token 输出、开环到达率压测下 P99 E2E < 300ms 并尽量提并发。
- 基线（vllm-ascend 0.30.0rc2 + CANN 9.2.0，bt4096 / max-num-seqs16 / async-scheduling / CPU 绑定）吞吐随并发线性增长（rate1→16 吞吐 508→8120 tok/s），但 P99 E2E 324→961ms；mean ITL 11.85ms 而 P99 ITL 72.71ms，尾部单步慢 6.1 倍。
- 优化对象是尾部单步延迟（P99 ITL / P99 E2E），不是算力或吞吐。

## Analysis

- 三层时间分解：prefill 500token 约 61ms 其中 GEMM 合计仅 6.4ms；KV 全程 0 抢占 0 驱逐；11 项纯 PyTorch/CANN 微基准 9 胜 1 平 1 负于对照机，排除硬件短板。异常是一个与 token 数无关的固定尖峰：输入 200→500（prefill 计算量 2.5 倍）P99 不动（312.7/308.8/314.4），bt 512~4096 平坦。
- 机制：`vllm/config/compilation.py` 中 `FULL_DECODE_ONLY=(FULL,NONE)`、`FULL_AND_PIECEWISE=(FULL,PIECEWISE)`。请求 `FULL` 时 `AscendGDNFusedAttentionBackend` 只支持 UNIFORM_BATCH（不够 ALWAYS），走降级分支 → 混合步 mixed_mode=NONE 裸跑 eager，数百 kernel 逐个发射，即约 73ms。
- 陷阱（事实，源码定位）：`vllm_ascend/platform.py:1333` 只要 `cudagraph_mode.has_full_cudagraphs()` 为真就 `splitting_ops=[]`。故“写 FULL 再补满 splitting_ops”结构性无效：APIServer dump 有 16 条、EngineCore dump 变 []，降级照旧。必须直接请求 FULL_AND_PIECEWISE（其 mixed_mode 返回 PIECEWISE≠FULL，不进降级分支）。
- 日志判据：生效时出现 `Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)`；降级时出现 `CUDAGraphMode.FULL is not supported with AscendGDNFusedAttentionBackend ... setting cudagraph_mode=FULL_DECODE_ONLY`。

## Change

- `--compilation-config` 直接请求 FULL_AND_PIECEWISE，并显式列出本模型实际命中的 16 个 splitting_ops（少一条即有混合步回落 eager）：

```json
{"cudagraph_mode":"FULL_AND_PIECEWISE",
 "cudagraph_capture_sizes":[1,2,4,8,16,24,32,64,128,256,512,1024,2048,4096],
 "splitting_ops":["vllm::unified_attention_with_output","vllm::unified_mla_attention_with_output",
   "vllm::mamba_mixer2","vllm::mamba_mixer","vllm::short_conv","vllm::qwen4_exp_ple_short_conv",
   "vllm::qwen4_exp_qsa_with_output","vllm::linear_attention","vllm::qwen_gdn_attention_core",
   "vllm::qwen_gdn_attention_core_fused_norm_packed","vllm::gdn_attention_core_xpu",
   "vllm::olmo_hybrid_gdn_full_forward","vllm::sparse_attn_indexer",
   "vllm::rocm_aiter_sparse_attn_indexer","vllm::deepseek_v4_attention","vllm::hpc_rope_norm_forward"],
 "pass_config":{"fuse_rope_kvcache_cat_mla":false}}
```

- 其余启动参数与基线完全一致（单变量）。`fuse_rope_kvcache_cat_mla` 被 splitting_ops 连带自动打开，本模型不用 MLA，实测开/关性能无差异（241.2 vs 242.2），保留 false 仅为配置意图显式。

## Verification

- 原始贡献者实测，开环 `vllm bench serve --dataset-name random --request-rate c --num-prompts c*50 --num-warmups 80`，500in/10out，关键档 3 次取中位/最差，同 session 同端口只改 cudagraph 模式。
- 双实例经轮询 LB：rate6 P99 E2E 314.4→241.0ms(-23.4%)、rate8 383.4→260.3ms(-32.1%)、rate16 626.6→413.8ms(-34.0%)；P99 ITL 72.71→45~49ms。单实例对照 rate3：471.9→293.5ms(-37.8%)，P99 ITL 73.0→46.1。改善量约 73ms 与诊断尖峰严丝合缝。
- 图捕获日志：`mixed prefill-decode, PIECEWISE` 16/16、`decode, FULL` 5/5，降级行 0 次。
- 正确性回归：真实文本 A/B（8 条中英文真实 prompt，greedy）文本 8/8、token 序列 8/8 一致，5/8 连 logprob 逐位相同，其余最大 |Δ|=6.9e-2。随机 token 极限灵敏度 harness 160/160 有微差、2/16 序列翻转，翻转内容为退化随机序列（bf16 重编译近并列概率翻面），非质量回归。

## Limits

- 实测限于 vllm-ascend 0.30.0rc2 + CANN 9.2.0 + A3/Ascend910_9392；splitting_ops 列表与模型算子强相关，换模型须重列。
- piecewise 重编译改变 bf16 数值，真实输入输出文本一致但随机 token 灵敏度测试必然报警；对数值逐位一致有硬要求的场景需另评估。
- 达标并发 c≈2→8（rate8 三次 259.9/260.1/262.9 全 <300，rate9=320 超线）；c16 仍 414ms 未达标。残余瓶颈为 causal_conv1d_update 回退 PyTorch 的逐请求 host 同步，属另一问题。
- 同栈否定性结论（仅仅作边界参考，未单独成条）：W8A8 量化 c8 反更差、TP=2 对单 die 装得下的 4B 纯付通信、MTP 短输出负收益。