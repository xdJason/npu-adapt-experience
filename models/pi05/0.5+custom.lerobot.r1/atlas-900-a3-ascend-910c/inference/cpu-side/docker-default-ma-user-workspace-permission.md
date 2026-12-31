---
type: Experience
kind: fix
id: pi05/0.5+custom.lerobot.r1/atlas-900-a3-ascend-910c/inference/cpu-side/docker-default-ma-user-workspace-permission
title: 训练镜像默认用户 ma-user 写挂载工作目录 Permission denied：以 --user root 启动容器
summary: ModelArts/atelier pytorch_ascend 镜像默认 USER ma-user（uid 1000），挂载的宿主机工作目录属 root:root 755，容器内创建 venv 报 Errno 13 Permission denied；docker run 加 --user root 重建容器后正常。
model: pi05
version: 0.5+custom.lerobot.r1
target: atlas-900-a3-ascend-910c
stage: inference
side: cpu-side
category: environment
status: verified
tags: [docker, container, user, permission, ma-user, mount]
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

- 在 Atlas 900 A3 宿主机上用训练镜像启动常驻容器并挂载宿主机工作目录：`docker run -d --name <CONTAINER> --shm-size=64g ... -v <HOST_WORKSPACE>:<HOST_WORKSPACE> -w <HOST_WORKSPACE> --entrypoint bash <IMAGE> -c 'sleep infinity'`（同时映射 `/dev/davinci*`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 与 `/usr/local/Ascend/driver`、`/usr/local/dcmi`）。
- 在容器内创建 Python 虚拟环境时报错：

```text
Error: [Errno 13] Permission denied: '<HOST_WORKSPACE>/env/pi05-adapt-831'
```

## Analysis

- `docker inspect <IMAGE>` 显示镜像配置 `User=ma-user`；`docker exec <CONTAINER> id` 输出 `uid=1000(ma-user) gid=100(ma-group)`。
- 宿主机 `<HOST_WORKSPACE>` 属 `root:root`、权限 `drwxr-xr-x`，容器内 ma-user 无写权限。NPU 映射本身正常（无设备映射时报的是另一类 torch_npu 扩展加载错误）。
- 首次容器已按镜像默认用户创建，挂载目录权限未提前授予该 uid。

## Change

实测在隔离实验环境另建容器时指定 `--user root` 后可以写入。下面仅展示启动参数差异。保留原容器，用新的容器名，仅挂载获准使用的实验目录，沿用原任务获分配的设备。

```bash
docker run -d --name <NEW_CONTAINER> --user root --shm-size=64g \
  --device /dev/davinci0 ... --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v <HOST_WORKSPACE>:<HOST_WORKSPACE> -w <HOST_WORKSPACE> \
  --entrypoint bash <IMAGE> -c 'sleep infinity'
```

## Verification

- 重建后 `docker exec <CONTAINER> id` 输出 `uid=0(root) gid=0(root)`；venv 创建与后续依赖安装成功。
- 同容器内 `torch.npu.is_available()=True`、`device_count=16`，并在 3 个真实 LIBERO 样本上完成 π0.5 推理（输出 `(50,7)`、`finite=True`）。

## Limits

- 该问题发生在 π0.5 的 NPU 镜像部署阶段。优先为默认用户提供可写工作目录。`--user root` 提高容器权限，生产环境需评估安全风险。
- 未在宿主机实际验证 chown/chmod 方案；不同镜像的默认 USER 与挂载目录权限可能不同。
