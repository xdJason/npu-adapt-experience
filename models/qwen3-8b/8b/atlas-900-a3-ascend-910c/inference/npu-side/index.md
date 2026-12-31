# Concepts

* [Qwen3-8B 短输出高并发 DP=2/TP=1 优于 TP=2 单副本，达标并发 6→9 req/s](dp2-over-tp2-capacity.md)
* [Qwen3-8B A3 双 die TP=2 默认 FULL_AND_PIECEWISE 11 档捕获触发 EE1023，改 FULL_DECODE_ONLY 启动](ee1023-full-decode-only-dual-die.md)
* [Qwen3-8B gmu0.90 加 max-model-len8192 致 cudagraph 捕获期 Failed to apply for memory，降 0.85 加 4096](gmu090-mml8192-capture-oom.md)
* [Qwen3-8B random 无前缀复用负载关 prefix caching，rate8 P99 E2E 315.71→306.19ms](no-prefix-caching-random-workload.md)
