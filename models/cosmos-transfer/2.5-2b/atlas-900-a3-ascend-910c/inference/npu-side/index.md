# Concepts

* [I2V 交叉注意力未透传 backend，默认 TransformerEngine 在 NPU 网络构建时失败](attention-backend-not-forwarded-transformer-engine.md)
* [2 die CFG 并行把 cond/uncond 分给两个 rank：720p/35 步 E2E 684→411 s，略慢于 CP=2](cfg-parallel-two-die-cond-uncond-split.md)
* [CP 下并行 tokenizer 分摊 VAE decode：4 die 720p/35 步 268→234 s，但 CP8 与 480p 可回退](parallel-tokenizer-decode-conditional-gain.md)
* [Transformers 的 NPU flash-attn 包装透传 softmax_scale=None，Qwen2.5-VL 文本编码器前向报 scale 类型错误](transformers-npu-flash-attn-missing-softmax-scale.md)
* [按 head 做 all-to-all 的 Ulysses CP：720p/35 步单条延迟 684→401→268→187 s](ulysses-context-parallel-head-all-to-all.md)
