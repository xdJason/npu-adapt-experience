# Concepts

* [Qwen3-4B 短输出高并发 DP=2 加 9 档图捕获优于 TP=2，达标档位 20→26 且 P99 E2E -60%](dp2-graph9-short-output-throughput.md)
* [Qwen3-4B draft_model 投机初始化崩溃 'function' object has no attribute update_draft_model_metadata，hasattr 保护绕过](draft-model-init-aclgraph-order.md)
* [Qwen3-4B A3 双 die 默认 19 档 cudagraph 捕获触发 EE1023 流资源耗尽，精简到 9 档启动](ee1023-graph-capture-stream-quota.md)
* [Qwen3-4B FULL_DECODE_ONLY 加 MNS 派生捕获尺寸在 graph capture 阶段 native abort，换回 FULL_AND_PIECEWISE 固定 9 档](full-decode-only-capture-native-abort.md)
* [Qwen3-4B 残留 vllm 进程占 HBM 致 Engine core initialization failed 被误判配置错误，启动前确认并释放本任务残留占用](hbm-residual-process-cleanup.md)
* [Qwen3-4B msprof 包后台拉起的 vllm 提前退出报 Failed to find profiling data，前台运行加手动导出](msprof-foreground-and-manual-export.md)
* [Qwen3-4B 单并发长输出 TP=2 优于 DP=2，TPOT 10.36→7.50ms 与高并发 DP2 结论互斥](single-stream-tp2-over-dp2.md)
* [Qwen3-4B TASK_QUEUE_ENABLE=2 与 NPU 图捕获互斥致引擎拒绝启动，改 1 保图](task-queue-enable-2-graph-conflict.md)
