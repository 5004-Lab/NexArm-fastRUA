# NexArm-fastRUA

将 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 的视觉语言模型、SAM3 感知和 Python 工具闭环接入 Hiwonder NexArm。GPU 服务器负责推理及生成代码的系统隔离执行，NexArm 主机使用现有 `nexarm-console` 采集 RGB-D 和执行已检查的运动。上游固定为 `652562b661f726fa02150ff681ce79fe9fd035ce`，保留原许可证和署名。

**已部署 4B BF16 推理与 SAM3，完成 16 姿态手眼标定，独立验证最大误差 3.023 mm；工具点现场实测 380 mm，预测 384.469 mm。真实抓取尚未完成，当前运动范围待补齐。** 详细结果见 [部署验收记录](docs/DEPLOYMENT_STATUS.md)。

## 两机部署

| 角色 | 目录 | 入口 |
| --- | --- | --- |
| GPU 推理机 | `/mnt/disk_2T/wangji/projects/NexArm-fastRUA` | `127.0.0.1:18880`，Fast-RUA 与 SAM3 |
| NexArm 主机 | `/home/ztl/NexArm-fastRUA` | SSH 隧道 `127.0.0.1:18880` |
| 已有控制台 | `/home/ztl/nexarm-console` | `127.0.0.1:8765` |
| 校准控制器（按需启动） | 同一驱动，内存中应用实测换算 | `127.0.0.1:18865` |

密码、控制密钥和私钥不保存在仓库。GPU 服务仅监听本机，经 SSH 隧道访问。隧道专用公钥仅允许转发 GPU 的 `127.0.0.1:18880`。启动 GPU 服务不会自动启用机械臂控制或执行任务。

机器人 ARM 内核不支持上游完整 Landlock/seccomp；生成的 Python 因此在 x86 GPU 机的隔离进程执行，通过受限数据 RPC 请求机器人端工具。远端执行器在系统隔离不可用时拒绝启动，不会退回到机器人端执行任意 Python。

机器人端：

```bash
cd /home/ztl/NexArm-fastRUA
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json doctor
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json run \
  --task '观察桌面上的黄色螺丝刀和绿色容器，检查抓取前提条件；不要移动机械臂。' --turns 3
```

检查结果和每轮观察、模型响应、隔离工具调用、延迟及错误保存在 `.runs/`。`doctor` 在条件未满足时退出码为 2，并保存具体原因。

当前 `nexarm.local.json` 读取恢复后的原控制台，只用于观察；`nexarm-calibrated.local.json` 指向带实测关节换算的独立控制器。实际配置使用 `observation_cameras: ["head", "external"]`，`head` 为腕部 D405。可读取第三路 USB 相机，但它当前未连接，不作为两路配置的必需条件。

完成物理标定、工具点核验及工作区配置后，有人在现场看护时执行：

```bash
systemctl --user start nexarm-fastrua-console.service
.venv/bin/nexarm-fastrua --config configs/nexarm-calibrated.local.json run --execute \
  --task '将桌面上指定的小物体抓起并放到指定区域；遇到不确定或拒绝立即停止。'
```

`--execute` 会真实驱动机械臂。执行前读取实测供电、关节反馈、控制权和标定状态。程序结束或异常退出请求停止；原驱动的心跳租约和运动保护继续生效。校准控制器占用硬件期间，原 `8765` 页面不提供控制；停止 `nexarm-fastrua-console.service` 会恢复原控制台。现场使用硬件急停。

## 支持范围与性能边界

- 默认模型是官方 `haodong123/Fast-RUA-4B-SFT`，使用 Transformers BF16；SAM3 使用 `facebook/sam3` 的 Hugging Face 格式权重。两者均核验发布方 SHA-256。此配置用于约 24 GB 显存的单卡，实际峰值及延迟以部署记录为准。
- 官方论文的主模型为 27B；27B BF16 仅权重就超过该卡显存。本项目没有声称完成 27B 的 SFT/RL 训练、论文成功率或小于 1 秒的复现。若测试量化 27B，需单独记录量化误差、峰值显存和性能。
- 官方实机为 Franka FR3 + Robotiq。NexArm 有五个机械臂关节与一个夹爪关节；本适配器提供保持当前朝向的位置控制，拒绝任意六自由度朝向、接触覆盖和自动回零。需要改变抓取朝向时，应先提供经过实机验证的底层技能。
- 模型使用米，原控制台使用毫米；转换集中在适配器。关节控制使用度。只暴露一个机械臂 `left`，不沿用仿真桌高或 Franka 坐标。
- D405 的原始 Z16 用于测量；过滤预览不用于几何。使用该台相机出厂彩色/深度内参和外参，把 RGB 校正、原始深度重投影到同一彩色针孔坐标系。无效深度保持缺失。D405 在腕部时，通过手眼外参与同步实测关节更新每帧到基座的变换。其余两路 USB RGB 仅用于观察。
- SAM3 Transformers 服务提供文本分割，明确拒绝点/框提示；如需完整提示接口，可配置官方 SAM3 服务。
- 没有力传感器或物体接触反馈。夹爪遇阻、追踪偏差或物体滑落必须检查；不能从夹爪目标位置推出抓取成功。控制台碰撞检查仅覆盖已配置几何。

## 新机器安装

```bash
git clone --recurse-submodules https://github.com/5004-Lab/NexArm-fastRUA.git
cd NexArm-fastRUA
bash scripts/install_robot.sh
cp configs/nexarm.example.json configs/nexarm.local.json
```

如果系统未安装 `python3-venv` 的 `ensurepip`，可以使用已有 pip 向新虚拟环境安装，而不修改原环境：

```bash
python3 -m venv --without-pip .venv
/path/to/existing/python -m pip --python .venv/bin/python install pip -e '.[test]'
```

GPU 环境需 PyTorch CUDA 12.8 / Blackwell 支持。可在独立环境安装 `pip install -e '.[gpu]'`；本次部署通过只读复用已有 CUDA 环境的系统包创建新虚拟环境，覆盖的新包仅装入项目环境。实际版本见部署记录。

```bash
python scripts/download_models.py --repo haodong123/Fast-RUA-4B-SFT --output /path/to/Fast-RUA-4B-SFT
python scripts/download_models.py --repo facebook/sam3 --output /path/to/sam3
MODEL_PATH=/path/to/Fast-RUA-4B-SFT SAM3_PATH=/path/to/sam3 bash scripts/start_gpu.sh
```

下载器需要 `aria2c`，支持续传、重试和 SHA-256 校验。配置用户服务可参考 `deploy/`。GPU 单进程串行调度两个模型，避免同时推理造成显存峰值叠加。当前服务不提供流式输出或 DFlash2。

## 标定与验收

详细步骤见 [标定说明](docs/CALIBRATION.md)。本工位 D405 随腕部运动，使用 `handeye-capture` / `handeye-solve`；已提供固定相机对应点方案作为另一安装方式。`calibration`、`tcp_verified`、`workspace_m`、`table_z_m` 均须根据现场测量配置；默认未填写，实际执行会拒绝。不能用仿真或示例矩阵代替实测标定。

```bash
python -m pytest -q
```

测试覆盖米/毫米转换、低压拒绝、无运动模式、控制边界、原始深度、外参独立验证和上游 Linux 隔离执行器。测试通过不代表物理抓取成功。

## 开发与更新

项目代码位于 `nexarm_fastrua/`，官方代码作为 `upstream/Fast-RUA` 子模块保存。原生模型使用只读几何参数与无运动 FK 回复核验，保留原控制台文件。位置规划保持当前俯仰和腕部滚转，保留滚转及夹爪的原始编码器目标，避免角度量化造成额外动作。更新上游需明确更新子模块提交并重新验收。

```bash
git pull --ff-only
git submodule update --init --depth 1
.venv/bin/python -m pip install -e .
```

本项目按 Apache-2.0 发布；上游和权重依各自许可证使用。论文与官方实现见 [Fast-RUA 项目](https://roboterax.github.io/Fast-RUA/)。
