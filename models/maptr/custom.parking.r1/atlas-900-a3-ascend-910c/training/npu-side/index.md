<!-- description: 训练 NPU 侧：算子、数值与通信。 -->

# Concepts

* [aclnnMinDim 161002：float64 张量链路逐点上抛 fp32](aclnnmindim-float64-161002.md)
* [MMCV 每步裁剪梯度，每 50 步记录一次 grad_norm](mmcv-grad-norm-log-interval.md)
* [用 NpuFusedAdamW 避免 AdamW 每步 2044 次逐参数标量读取](npu-fused-adamw-gradnorm-desync.md)
* [_parse_losses 逐 loss 项零载荷 all_reduce 合并为一次 stack+all_reduce](parse-losses-per-item-allreduce-merge.md)
