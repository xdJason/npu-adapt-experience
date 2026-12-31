# Concepts

* [Qwen3.5-4B 新栈 DP=2 内部负载均衡比双实例外部 LB 高压区快 6-7% 且波动小 6 倍](dp2-internal-lb-vs-external-lb.md)
* [Qwen3.5-4B GDN/mamba 状态强制依赖 chunked prefill，关闭触发 align 断言启动失败](gdn-mamba-forces-chunked-prefill.md)
* [Qwen3.5-4B GDN 算子 objcopy 重命名加 ld.lld -r 合并致 507015 aicore 异常，改官方 asc_opc 打包逐位一致](gdn-op-repack-507015-asc-opc.md)
* [Qwen3.5-4B 混合 prefill-decode 步裸跑 eager 致 P99 ITL 72.7ms 尖峰，FULL_AND_PIECEWISE 进图消除](mixed-step-piecewise-cudagraph-73ms-spike.md)
* [Qwen3.5-4B 同机同配置只换镜像 vllm-ascend rc2→0.30.0 正式版加 CANN 9.2.1，P99 E2E -9%](rc2-to-ga-cann921-uplift.md)
* [Qwen3.5-4B SGLang 在 910C 启动崩溃 FP32 initial_state only supported on Ascend950，改 mamba-ssm-dtype bfloat16](sglang-910c-mamba-ssm-dtype-bf16.md)
