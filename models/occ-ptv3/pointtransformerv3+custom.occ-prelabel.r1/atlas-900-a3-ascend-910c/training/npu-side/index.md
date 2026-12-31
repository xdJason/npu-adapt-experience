<!-- description: 训练 NPU 侧：算子、数值与通信。 -->

# Concepts

* [HCCL EJ0003 端口绑定失败（重启后）：清 /dev/shm 残留 + 延时重启 + 超时加固](hccl-port-residue-ej0003.md)
* [SerializedPooling 逐层 torch.unique 全体搬运 CPU（109ms/次）→ sort+diff+cumsum 全 NPU 向量化](serializedpooling-unique-cpu-roundtrip-eliminate.md)
* [16die 进程静默消失（日志止于 Start Training）：推断单 die OOM，降 bs/grid 后跑通](silent-exit-single-die-oom.md)
* [spconv → mx_driving.spconv 接口层替换 + replace_feature monkey-patch](spconv-mx-driving-replacement.md)
