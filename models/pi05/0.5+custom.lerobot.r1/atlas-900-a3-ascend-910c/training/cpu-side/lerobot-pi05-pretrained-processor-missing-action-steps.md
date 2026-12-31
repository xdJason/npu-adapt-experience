---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/training/cpu-side/lerobot-pi05-pretrained-processor-missing-action-steps
title: 加载新版 pi05_base 处理器配置报 relative_actions_processor 未注册
summary: 在 LeRobot 0.3.4 + pi05.patch 上加载带 relative/absolute 动作步骤的 pi05_base 处理器 JSON 时 make_pre_post_processors 报注册表 KeyError；补齐两个兼容步骤并在基础包注册后训练恢复，禁用状态下行为不变。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: training
side: cpu-side
category: environment
status: verified
tags: [lerobot, processor-registry, checkpoint-compatibility, pi05-base]
stack_npu: Atlas 900 A3 / Ascend 910C（8 卡 16 die）
stack_os: Huawei Cloud EulerOS 2.0 aarch64（容器）
stack_python: "3.11.10"
stack_cann: "8.3.RC1"
stack_driver: "25.5.5"
stack_torch: "2.7.1"
stack_torch_npu: 2.7.1.post1
stack_framework: lerobot 0.3.4（b954337 + pi05.patch）+ transformers 4.53.3
updated: 2026-12-30
---

## Context

本条记录 openpi π0.5 的 LeRobot 定制适配环境，验证范围限于下述配置。

在 Ascend 910C 单机 8 卡（16 die）上使用 `koch_test` 数据集与 `pi05-base` 预训练权重训练 π0.5。当 pretrained_path 指向新版 `lerobot/pi05_base` 权重目录时，训练在创建策略后、创建优化器前退出，各 rank 报同一错误：

```text
File ".../src/lerobot/processor/pipeline.py", line 835, in _resolve_step_class
  step_class = ProcessorStepRegistry.get(step_entry["registry_name"])
KeyError: "Processor step 'relative_actions_processor' not found in registry..."
ImportError: Failed to load processor step from registry. "Processor step 'relative_actions_processor' not found in registry..."
```

该权重目录的 `policy_preprocessor.json` 含 `relative_actions_processor`，`policy_postprocessor.json` 含 `absolute_actions_processor`，两者 `enabled` 均为 `false`。

## Analysis

- 新版 checkpoint 的处理器配置已经写入上游后来新增的相对/绝对动作转换步骤，而所用的 LeRobot 0.3.4 代码（b954337 + pi05.patch）没有对应模块和注册项；`DataProcessorPipeline.from_pretrained` 按 JSON 中的 `registry_name` 解析步骤时抛出 `KeyError` 并包装为 `ImportError`。
- 配置里两个步骤都处于禁用状态，本 checkpoint 只需要它们能装载且不改变张量；失败点在模型权重加载之后的处理器装配，而非数据集或权重文件本身。
- 仅删除处理器 JSON 里的步骤也能绕过，但会让模型目录与上游保存的配置不一致；补注册兼容实现可保留原 checkpoint。

## Change

在训练代码中补充兼容步骤，并从 `lerobot.processor` 导出以触发注册，未修改下载的权重目录：

```python
# src/lerobot/processor/relative_action_processor.py
@ProcessorStepRegistry.register("relative_actions_processor")
@dataclass
class RelativeActionsProcessorStep(ProcessorStep):
    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=list)
    action_names: list[str] | None = None

    def __call__(self, transition):
        state = ...  # 从 observation 读取 OBS_STATE 并缓存
        if state is not None:
            self._last_state = state
        if not self.enabled:
            return transition
        ...
```

`AbsoluteActionsProcessorStep` 同样以 `absolute_actions_processor` 注册；`enabled=False` 时直接返回 transition。随后在 `src/lerobot/processor/__init__.py` 中增加：

```python
from .relative_action_processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep
```

## Verification

- 在训练容器内分别加载 `policy_preprocessor.json` 和 `policy_postprocessor.json`，步骤列表中出现 `RelativeActionsProcessorStep` 与 `AbsoluteActionsProcessorStep`。
- 修复前：09:52:10 启动的 `train_095210.log` 于 09:54:25 报上述 `ImportError` 退出。修复后：10:30:11 重启的 `train_103011.log` 通过处理器装配，10:32:30 记录 `step:20 ... loss:0.218 ... grdn:1.802`，10:33:37 记录 `step:100 ... loss:0.048 ...`，训练继续运行。证据为本机实测训练日志。

## Limits

- 仅验证 LeRobot 0.3.4（b954337 + pi05.patch）与 `enabled: false` 的该版 `pi05_base` 处理器配置；相对/绝对动作的启用路径未训练验证，`absolute_actions_processor` 启用时还需与相对步骤建立配对。
- 其他模型仓库、其他 LeRobot 版本或启用了相对动作的 checkpoint 不适用；若上游已补齐步骤或换用旧版 checkpoint，则无需该补丁。
