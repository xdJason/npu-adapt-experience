# Concepts

* [Attention FLOPs 漏乘 2：应为 4·S²·H·D，旧算力/MFU 全部少算一半](attention-flops-missing-factor-two.md)
* [Distilled Edge 配置在 NPU 上加载失败：experimental 枚举、teacher stub 与 FP32 t-embed 策略](distilled-edge-experimental-checkpoint-loading.md)
* [上游配置把 VAE/文本编码器写死在 s3:// 路径，checkpoint_db 优先本地资产映射才能离线加载](local-asset-map-for-s3-checkpoints.md)
* [共享 env.sh 把 ASCEND_RT_VISIBLE_DEVICES 重置为 0，多 die rank1 报 Invalid device ID](multidie-env-script-resets-visible-devices.md)
* [Sharpness 对 seed 极敏感：3 clips×3 seeds 的均值 1599/1654/806，不能单 seed 下质量结论](sharpness-seed-sensitive-use-multiple-metrics.md)
* [固定 prompt 预计算文本嵌入并跳过 7B 编码器加载：CP8+tokenizer 的 E2E 199→143 s](text-embedding-cache-skip-text-encoder-load.md)
* [NPU 的 torch+cpu 使 Transformers 判定 FlashAttention 不可用，文本编码器 import 被 assert 阻断](transformers-flash-attn-availability-on-torch-cpu.md)
* [视频安全护栏类别表漏掉 index 2，Violence 预测被当 Unknown 放行](video-guardrail-missing-violence-label.md)
