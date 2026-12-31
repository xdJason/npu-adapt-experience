# Concepts

* [Predict 的 CP=2 必须走 minimal_a2a：单条 720p/35 步 V2W 以 2 die 从 978 降至 544 s](cp2-minimal-a2a-route.md)
* [采样后 TE reload 从 34 s 降到 6–8 s：先 empty_cache 清 allocator 缓存](empty-cache-before-text-encoder-reload.md)
* [fused_infer_attention 只对 minimal_a2a 生效：torch 后端“无收益”是测错路径，CP2 500→497 s](fused-infer-attention-minimal-a2a-only.md)
* [TE RMSNorm 融合为 npu_rms_norm：CP2 720p/35 步 V2W 497→488 s](fused-rmsnorm-npu-rms-norm.md)
* [BF16 RoPE 改走 npu_rotary_mul：CP2 720p/35 步 V2W 总耗时 544→513 s，输出逐位一致](fused-rope-npu-rotary-mul.md)
* [单进程多视角 CP=1 时 CP 组为 None：encode/decode 的 get_process_group_ranks 报 KeyError](multiview-cp1-none-group-fallback.md)
* [多视角 DiT 的 Attention/I2VCrossAttention 漏传 backend，回落到不存在的 TransformerEngine](multiview-dit-attention-backend-forwarding.md)
* [七视角一次性 VAE encode 单die OOM：逐视角 encode/decode 再 cat，480p 峰值降到 45 GB](multiview-per-view-vae-encode-decode.md)
