# NexArm-fastRUA

[Weld-RUA 焊接操作经验研究台](docs/WELD_RUA.md) 支持视频时序解读、操作经验图谱、连续轨迹学习和三维仿真迁移。可追踪小样本训练、联合微调和残差策略更新，在独立实验页查看留出评估。视频和研究数据单独保存。

将 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 的视觉语言模型、SAM3 感知和 Python 工具闭环接入 Hiwonder NexArm。GPU 服务器负责推理及生成代码的系统隔离执行，NexArm 主机使用现有 `nexarm-console` 采集 RGB-D 和执行已检查的运动。上游固定为 `652562b661f726fa02150ff681ce79fe9fd035ce`，保留原许可证和署名。

**已部署 Fast-RUA-4B-SFT BF16 + SAM3、LIBERO 仿真及真机工作台。真机已实际执行绿色积木抓取、抬升、转运和松爪，首次联调包含中断恢复，最终结果尚未由模型确认。** 单格实测 24 mm 的标定在新姿态点位最大误差约 7.5 mm，原始深度点位 RMS 约 6.7 mm；通用精密运动标定仍待核验。较早记录见 [部署验收记录](docs/DEPLOYMENT_STATUS.md)。

## 任务与训练工作台

在 **强化学习** 页面设计任务、构建指令集或 LIBERO 轨迹集、运行 4B LoRA 监督微调与 DPO 偏好后训练。离线查看可运行 `python scripts/run_task_studio.py` 并访问 [本地工作台](http://127.0.0.1:8794/fastrua/rl/)。详见 [任务示例、数据流程和更新说明](docs/TASK_STUDIO.md)。本地模式不控制真机、不启动 GPU 训练。

### 焊接仿真

在 **强化学习 → 焊接仿真** 中选择板面对角焊、斜向角焊等七种接头，查看三维轨迹、采集控制器示范，训练与回放残差策略。使用本地 CPU 即可运行。见[实验步骤、数据定义与对照结果](docs/WELDING.md)。

在 **混合训练** 比较不同策略，留出未参加训练的接头。**焊工示范** 支持视频跟踪、示范增强、技能续训、联动三维回放与 Fast-RUA 多模态微调数据构建。详见[第二阶段实验与视频来源](docs/WELD_SKILLS.md)。公开演示视频 [MIG welding.webm](https://commons.wikimedia.org/wiki/File:MIG_welding.webm) 由 Chris MacDonald 拍摄，按 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 使用。

## 两机部署

| 角色 | 目录 | 入口 |
| --- | --- | --- |
| GPU 推理机 | `/mnt/disk_2T/wangji/projects/NexArm-fastRUA` | `127.0.0.1:18880`，Fast-RUA 与 SAM3 |
| NexArm 主机 | `/home/ztl/NexArm-fastRUA` | SSH 隧道 `127.0.0.1:18880` |
| 已有控制台 | `/home/ztl/nexarm-console` | `127.0.0.1:8765` |
| 真机控制模型 | 原控制器内存中应用实测换算 | 沿用 `8765`，无需切换串口服务 |
| 真机工作台 | 原 LAN 网关 | `http://10.206.95.245:8766/fastrua/real/` |
| LIBERO 仿真 | GPU 服务器独立模拟器环境 | GPU `127.0.0.1:18881`，控制台 `/fastrua/` |

密码、控制密钥和私钥不保存在仓库。GPU 服务仅监听本机，经 SSH 隧道访问。隧道专用公钥仅允许转发 GPU 的回环端口 `18880`（推理）与 `18881`（仿真）。启动 GPU 服务不会自动启用机械臂控制或执行任务。

机器人 ARM 内核不支持上游完整 Landlock/seccomp；生成的 Python 因此在 x86 GPU 机的隔离进程执行，通过受限数据 RPC 请求机器人端工具。远端执行器在系统隔离不可用时拒绝启动，不会退回到机器人端执行任意 Python。

机器人端：

```bash
cd /home/ztl/NexArm-fastRUA
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json doctor
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json run \
  --task '观察桌面上的黄色螺丝刀和绿色容器，检查抓取前提条件；不要移动机械臂。' --turns 3
```

检查结果和每轮观察、模型响应、隔离工具调用、延迟及错误保存在 `.runs/`。`doctor` 在条件未满足时退出码为 2，并保存具体原因。

当前 `nexarm.local.json` 连接原 `8765` 控制器，并通过 `deploy/nexarm-console-geometry.conf` 在原进程内应用实测关节换算。相机配置为 `head`（腕部 D405）和 `external`；第三路 USB 相机当前未连接。

## 真机工作台

真机任务默认持续推理到任务结束或操作员停止。收到松爪停稳回执后，工作台只记录已松爪，直接进入下一件，不再请求模型验收入盒。停稳回执保留实测位置和残差，后续路线仍按实测姿态检查碰撞与桌面净空。

批量抓放只保留当前任务的物体顺序。按左右顺序抓放时，先用外部相机排序，轮到每个目标时再用腕部 RGB-D 测量。目标被遮挡时从标定观测姿态重新取景。当前抓取的容器开口测量仅用于本件的路线和盒沿净空检查。运行记录和视频可供回看，后续任务不会从中读取坐标或取景姿态。

从工作台启动的任务会自动录制。结束后选择 **运行记录**，在 **真机画面** 标题栏选取视角，再点击 **导出 MP4**。外部相机、D405 伪彩深度、腕部 RGB、SAM3 智能体各为 640×480，四宫格为 1280×960，共用 5 fps 的时间轴。智能体画面在新观测到来时更新。旧任务没有录像时仍可查看原始快照。

网关通过独立进程调用 FFmpeg 与 libx264，录像保存在 `.runs/real/<任务编号>/video/`。录像失败信息见同一任务下的 `video.log`。磁盘可用空间低于 2 GiB 时停止录制，保留已录片段，任务继续运行。

导航中的 **Fast-RUA 真机** 对应 `http://10.206.95.245:8766/fastrua/real/`，沿用控制台登录。输入任务并点击执行后，任务原文传给 Fast-RUA，有效工具调用直接执行。当前支持把竖立的蓝色或绿色积木放入绿色容器，也可输入观察任务。抓取定位需要腕部 D405 看见积木并取得有效深度。

在 `observation_pose_pulses` 中配置手眼标定采集时实测的五个关节编码器值，即可用该姿态的俯仰作为自动观测角度的参考。目标在外部相机中可见而腕部缺少深度，或反投影与桌面不符时，抓放程序会检查腕部的观测路径、调整视角并重新测量。

四格分别显示外部 RGB、D405 原始深度预览、腕部 RGB、最新实际 SAM3 / 智能体输入。画面保留源分辨率，前端等比例完整缩放；独立腕部 USB 缺失时第三格使用腕部 D405 RGB，并标明来源。右侧显示模型代码、SAM3 结果、工具参数与返回、运动反馈及结束原因；工作台模式可选择历史记录与中间图片。记录位于 `.runs/real/`，首次导入的联调快照明确标注中断与恢复，不作为无中断评测。

```bash
.venv/bin/python scripts/run_real_pick_place.py configs/nexarm.local.json --automatic \
  --task '抓起桌面上竖立的绿色积木，放入绿色容器'
```

该命令会真实驱动机械臂，使用实测任务路点与原控制器运动检查，未将通用标定状态标记为已验收。退出时停止自身控制，现场需保持工作区清空并具备急停。页面更新仅需重启 `nexarm-control.service`，不要切换旧的独立串口控制器。通用 `nexarm-fastrua run --execute` 仍需完成物理标定及工具点核验。

## 控制台仿真入口

现有控制台导航中的 **Fast-RUA 仿真** 对应 `http://10.206.95.245:8766/fastrua/`，沿用原控制台登录。可选择 LIBERO 的四个任务套件、任务编号与种子，加载 MuJoCo 场景或运行当前 Fast-RUA-4B-SFT。页面铺满可用宽度，提供主视角/腕部 MJPEG 实时画面、模型决策/感知/规划/动作时间线、物理步数、具体结束原因；可选启用 H.264 录像回放与下载。页面中的停止按钮只停止该仿真任务。

画面在模拟器物理进程中直接采集；运动阶段按 20 Hz 控制步推进、每两个步骤取帧，录像默认关闭，设置 `NEXARM_SIM_RECORD=1` 后以 10 fps 保存。模型推理期间模拟器姿态保持不变，启用录像时保留实际等待时间。完整模型代码、工具输出、错误和所有动作保存在 `.runs/simulation/`；界面将原始日志折叠，避免日志挤占实时画面。

当前推理窗口为 `24,576 token`（可用 `MAX_CONTEXT_TOKENS` 配置）；上下文过长时保留原始任务与最近完整工具交互，移除较早对话轮次，Python 变量与全部实验记录保留。图像窗口为 4 张，默认模型预算为 20 轮。旧的 12,000 token 限制曾在第 8 次请求中断任务，记录仍保留，没有将其计为模拟器成功。

该环境模拟 Franka Panda，尚未替换为 NexArm 运动学；仿真结果不能证明 NexArm 真机相机标定正确。此入口运行已训练模型，不会自动启动 SFT/GRPO 训练。

GPU 使用独立 `nexarm-fastrua-sim.service`（回环端口 `18881`），机器人 SSH 隧道转发该端口，现有 LAN 网关仅为 `/fastrua/` 转发仿真服务。原真机控制路由保留。环境资产位于项目 `.sim/libero/`，仿真环境位于 `/mnt/disk_2T/wangji/envs/nexarm-fastrua-libero`，运行记录位于 `.runs/simulation/`。

首次安装：

```bash
BASE_PY=/path/to/python3.11 \
VENV=/path/to/nexarm-fastrua-libero DATA_DIR="$PWD/.sim/libero" \
  bash upstream/Fast-RUA/harness/scripts/setup/setup_libero.sh
/path/to/nexarm-fastrua-libero/bin/python -m pip install -r deploy/requirements-simulation.txt
```

GPU 仿真服务参考 `deploy/nexarm-fastrua-sim.service.example`；该工位的系统未注册 NVIDIA EGL vendor，服务使用 `deploy/nvidia-egl.json` 选择已安装驱动，支持无显示器离屏渲染。机器人运行 `scripts/install_console_simulation.py` 添加导航与网关覆盖配置，再构建原控制台页面并重启 `nexarm-control.service`。隧道公钥还需允许转发 `127.0.0.1:18881`。不将登录密码写入项目。

仿真「运行 Fast-RUA」和真机模型任务会按需启动 GPU 推理服务，等待 Fast-RUA 与 SAM3 都就绪后继续。仿真场景预览和真机复位可直接执行。释放显存时在 GPU 服务器执行 `systemctl --user stop nexarm-fastrua-gpu`，下次运行会重新加载权重。

## 快速复现顺序与准备

| 阶段 | 操作和交付 | 需要准备 |
| --- | --- | --- |
| 1. 预训练模型推理 | 现有 4B + SAM3 服务读取图像、分割、测量与生成工具调用 | 当前 5090、已下载权重、Linux 环境；已部署 |
| 2. 官方仿真评估 | 控制台先加载 LIBERO 场景，再运行一个固定任务和种子，保留成功或失败结果及图像 | 官方固定版本模拟器与资产；不需机械臂或重新训练 |
| 3. NexArm 真机单任务 | 按实测 24 mm 格长修正标定；已知点 TCP 悬停验收后，抓起小木块并放到胶带标记区域 | 固定棋盘、毫米尺、已知高度垫块、易抓取不反光物体、现场操作者 |
| 4. 训练复现 | Action/VQA 数据 → SFT → LIBERO 在线 GRPO → 导出权重 → 同任务评估 | 训练数据、多卡大显存集群、共享存储与实验记录；当前未启动 |

官方 [RL 实现](https://github.com/roboterax/Fast-RUA/tree/main/rl) 在 LIBERO 四套任务中使用 GRPO，同一任务/初态生成 8 条轨迹，以模拟器完成判定产生 0/1 奖励，更新模型生成的工具调用。它不等于直接在 NexArm 舵机上进行在线探索。官方还提供 RoboLab、RoboCasa、RoboTwin、RoboDojo 等仿真/评估后端，见 [官方评估说明](https://github.com/roboterax/Fast-RUA/tree/main/examples/eval)。

当前约 24 GB 的单卡先用于 4B 推理与低并发仿真。27B BF16 权重本身就超过显存；官方 27B SFT/GRPO 配置采用多卡/多节点，不能把单卡 4B 的功能运行记为原论文训练、成功率或小于 1 秒延迟复现。训练资源与数据见 [官方安装](https://github.com/roboterax/Fast-RUA/blob/main/docs/getting_started/installation.md) 和 [SFT 说明](https://github.com/roboterax/Fast-RUA/tree/main/sft)。

## 支持范围与性能边界

- 默认模型是官方 `haodong123/Fast-RUA-4B-SFT`，使用 Transformers BF16；SAM3 使用 `facebook/sam3` 的 Hugging Face 格式权重。两者均核验发布方 SHA-256。此配置用于约 24 GB 显存的单卡，实际峰值及延迟以部署记录为准。
- 官方论文的主模型为 27B；27B BF16 仅权重就超过该卡显存。本项目没有声称完成 27B 的 SFT/RL 训练、论文成功率或小于 1 秒的复现。若测试量化 27B，需单独记录量化误差、峰值显存和性能。
- 官方实机为 Franka FR3 + Robotiq。NexArm 有五个机械臂关节与一个夹爪关节；本适配器提供保持当前朝向的位置控制，拒绝任意六自由度朝向、接触覆盖和自动回零。需要改变抓取朝向时，应先提供经过实机验证的底层技能。
- 模型使用米，原控制台使用毫米；转换集中在适配器。关节控制使用度。只暴露一个机械臂 `left`，不沿用仿真桌高或 Franka 坐标。
- D405 的原始 Z16 用于测量；过滤预览不用于几何。使用该台相机出厂彩色/深度内参和外参，把 RGB 校正、原始深度重投影到同一彩色针孔坐标系。无效深度保持缺失。D405 在腕部时，通过手眼外参与同步实测关节更新每帧到基座的变换。其余两路 USB RGB 仅用于观察。
- SAM3 Transformers 服务使用同一官方检查点中的检测器和 Tracker，提供文字、正/负点和边框提示。图像编号和掩码格式兼容上游 SAM3 客户端，不用框近似替代点提示。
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
