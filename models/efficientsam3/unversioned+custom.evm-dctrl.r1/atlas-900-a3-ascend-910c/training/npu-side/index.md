<!-- description: 训练 NPU 侧经验：算子、设备执行与验证方法。 -->

# Concepts

* [DDP find_unused_parameters 的 _DDPSink 与 torch_npu profiler RECORD 态冲突，单卡采集需解包 module](ddp-nddp-sink-conflicts-with-profiler-record.md)
* [分布式初始化与集合通信硬编码 nccl，NPU 环境需泛化为 hccl](distributed-backend-nccl-to-hccl-generalize.md)
* [float64 张量在 NPU 静默降级 float32，匹配器数值路径需声明容差口径](float64-tensors-silently-cast-to-float.md)
* [torchvision roi_align 在 NPU 无算子实现，运行期静默回退 CPU](roi-align-silent-cpu-fallback-in-mask-head.md)
* [无 Triton 环境导入 sigmoid focal loss 即崩，需导入守卫回退原生实现](sigmoid-focal-loss-triton-import-guard.md)
