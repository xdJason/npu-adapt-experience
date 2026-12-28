# Concepts

* [上游配置把 VAE/文本编码器写死在 s3:// 路径，checkpoint_db 优先本地资产映射才能离线加载](local-asset-map-for-s3-checkpoints.md)
* [NPU 的 torch+cpu 使 Transformers 判定 FlashAttention 不可用，文本编码器 import 被 assert 阻断](transformers-flash-attn-availability-on-torch-cpu.md)
* [视频安全护栏类别表漏掉 index 2，Violence 预测被当 Unknown 放行](video-guardrail-missing-violence-label.md)
