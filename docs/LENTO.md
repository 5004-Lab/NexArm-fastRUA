# Lento 1.0 工作台

13005 的 `/fastrua/lento/` 使用 [RLinf/Lento-1.0](https://huggingface.co/RLinf/Lento-1.0/tree/47e7a4fd104a298165e3ac110b15200707e5e108) 权重。导航由本仓库和 [nexarm-console](https://github.com/5004-Lab/nexarm-console/tree/deploy/console-13005) 的 `deploy/console-13005` 分支共同提供。沿用原控制台的登录、Origin 和会话校验。模型、相机图像、标定、密钥和本地日志均不提交。

## 操作

真机任务开始和网关规划、执行前都会读取现场工具点状态。只有当前标定的夹持中心通过物理核验后才能启用 Lento 真机动作。手眼标定的重投影误差与实际两指中心误差需分别核对。核验方法见下方「TCP 自动核验」。等待核验期间仍可看相机、运行记录和 LIBERO。

- **真机执行** 选择快速或完整感知，输入任务。现场确认工作区内无人员、障碍物和易碎物，确保能立即停机。点击“启动真机自动执行”后，机械臂会按相机、模型和编码器回执连续动作，直至模型结束、操作员停止或控制器拒绝继续。没有逐步确认和固定轮数。保持发起页在线，始终在现场监看。操作员可以点击“停止任务”，遇到危险应立即使用现场停机装置。重新打开页面不会重放动作。
- 快速模式使用 Lento 同时决策和定位。完整模式调用分割前端和 Molmo2，服务未就绪时自动降级。实际定位引擎保存在回执中。位置以米为单位，界面换算为毫米。
- **LIBERO 仿真** 可选择 Spatial、Object、Goal、Long 共 40 个任务和种子。先预览初始状态，再运行指定轮数，0 表示持续运行。每次动作后从 MuJoCo 重新取图和测量，成功以仿真器为准。停止会取消推理并关闭此任务的独立子进程。
- **运行记录** 保留最近 30 次任务，可回看图像、代码、回执，下载 JSON。推理耗时是本机服务的实测用时，含冷启动。单卡共享环境不保证论文多卡时延。
- **连接恢复** 工作台短时离线时重新请求状态、会话和相机画面。连接恢复不会重放启动、确认、停止或真机运动指令。操作回执丢失时需核对任务记录与现场。

### 绿色盒口

当前实验台的薄荷绿色金属盒与实心绿色积木容易混淆。真机定位盒子时，使用腕部 D405 的完整内沿、盒沿深度和内部下凹区域测量开口。返回点位于盒沿高度，表示开口中心。外部 RGB 只用于对照容器外观，不能单独提供基座坐标。

抓取后若视野不完整，程序只在同一任务已测过盒口、外部固定视角的轮廓匹配且腕部当前深度支持原盒沿时沿用测量，界面显示对应的原始帧。未通过盒口校验的旧记录保留原始 JSON，页面不再用该点提示移动盒子。定位“绿色盒子前的红积木”时，盒子只作为参照物。

### 红色积木放入绿色盒子

这个流程针对桌上的单个红色积木。先使用腕部 RGB-D 分离红色顶面，结合多个有效深度点测量中心和高度。悬停时重新测量，发现偏移先重新对准。下探前复查同一顶面，夹爪未张开时不接近。合爪前同时检查实测位置、积木在腕部图像中的投影和外部画面。

合爪未检测到接触或开度未变化时停止，不再使用旧坐标重抓。接触后只接受一次 18 至 30 mm 的竖直试提。腕部仍有目标、开度稳定且外部画面显示目标上移后才允许搬运。盒口位置与净空未确认时禁止下降和松爪。运行记录会区分停稳、接触与提起证据。松爪后还需结合画面确认积木实际落入盒内。

### 自动换位取景

真机自动执行中，未看见目标、目标局部深度不足或盒口不完整时，先原位复拍。仍未定位时，Lento 根据当前腕部画面、外部画面、定位失败原因和已有取景记录选择下一个视角，也可决定停止。每次定位最多更换 5 个取景位置。可选动作包括抬高 19 至 38 mm（接近取景高度时按余量缩短），以及高度和可见空间允许时朝目标侧移动、小幅回撤或侧移。取景保持夹爪开度，不下发下降指令。每步以实测 TCP 为起点，沿用真机路径预检、画面复核和停稳回执。候选路径预检未通过时由 Lento 重新选择。发生控制器故障时不重试。

每次停稳后重新采集腕部 RGB-D 和外部画面，重新定位同一目标。成功后立即结束取景，让模型根据新画面和新坐标决定下一步。运行记录列出取景顺序与实测 TCP。定位始终失败、画面或控制异常时停止，不自动重发已提交的动作。该流程不用于仿真或只读预览。

## 接口与适配范围

真机执行沿用 Fast-RUA 的关节规划、实测反馈、控制租约、停稳回执和路径检查。动作前复核注册深度、现场位姿、供电和标定签名。Lento 不设独立的关节计数差门槛，不按计数差追加精调。每段从实测位置检查下一段路径，每个动作结束后重新读取相机和 TCP。停稳不能证明已到达目标或抓取成功。若动作受阻、反馈不匹配、失联或控制器报错，停止任务。机器人端失联保护与硬件限位保持有效。

夹爪规划会先读取 J6 实测角度。开度与请求的端点相差不超过 1°，或上次合爪接触停稳后仍保持相同开度时，网关不签发动作凭证，也不再次驱动夹爪。工作台将这类请求记为 `unchanged=true`、`executed=false`，重新取图和读取 TCP。1° 沿用现场位姿复核的角度容差，仅用于省去重复指令。夹持与释放结果仍需结合画面判断。

工作台的坐标预览、手动坐标运动与 Lento 共用 Fast-RUA 的 `Hover.plan_motion` 和 `Hover.follow_route`。预览只计算路径。手动运动沿用当前浏览器的控制权和心跳，断开后不重新使能。Lento 在现场步长、净空和已审核的路径范围内调用同一执行函数。回执同时报告停稳状态和实测位置偏差。

### TCP 自动核验

在「相机标定」使用 [TCP 四点标定](CALIBRATION.md#4-工具点和工作区) 取得工具局部偏移。观测和回执用实时工具旋转把偏移换算到基座，规划时换算回 Fast-RUA 的原生目标，并检查原始点与修正夹持中心的路径。腕部相机仍使用原始安装坐标系。任务锁定本次核验的配置版本，配置变化后旧计划作废。

真机页在空闲时通知网关启动只读核验。无需输入坐标、手动采集或勾选确认。采样要求真机停稳、未使能，控制器签名和 D405 配准与当前标定一致。核验不会取得控制权、发起运动、修改全局标定或继续旧任务。

网关读取三帧不同时间的腕部 RGB 和原始配准深度，拟合夹指表面的倾斜平面，在平面内分别提取两侧前缘，再将夹持中心变换回工具坐标系。拟合不使用预测 TCP 像素，也不平移原点。程序还读取与本次手眼标定完全匹配的留出样本，用当帧棋盘位姿和棋盘参考系将测得的夹持中心变换至基座坐标，与留出帧的实际关节反馈计算结果比较。留出样本用于交叉检查，棋盘参考系来自手眼标定，不能独立证明整个工作区的绝对精度。

现场与留出帧的最大三维偏差、现场与历史中心差不得超过现场配置与 5 mm 中较小的限值。连续帧相对中位数的最大偏差不得超过 1.5 mm 或限值的一半。遮挡、深度不足、标定不符或超出误差范围时保持暂停，页面显示原因，空闲时约每 12 秒自动重采。未通过时不自动写入补偿或放宽误差。

通过后页面恢复启动按钮，等待用户发起新任务。空闲时每两分钟重新测量，重启或标定变化后重新核验。网关只在进程内保存通过状态，`.runs/lento-tcp/auto-result.json` 是最近一次完整测量的诊断记录，不能用于恢复授权。原来的手填表单及提交接口已移除。

关节路径检查覆盖已配置的几何，无法检测全部外部障碍。深度复核不能代替现场观察。没有力传感器，夹爪停稳不能证明抓取或投放成功。

[RPent Lento](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/libero/lento) 定义了五类原语。本适配器限每轮一个带字面量参数的调用。语法约束与 AST 白名单共同检查输出，不执行生成的 Python。姿态保持不变，平移单位为米，相对位移上限为 0.15 m。

| 原语 | 行为 |
| --- | --- |
| `robo.ground(query="bowl")` | 定位可见表面，返回像素与可用的三维测量 |
| `robo.move_pose(xyz=[0.4,0,0.2])` | 绝对平移 |
| `robo.move_delta(dxyz=[0,0,0.02])` | 相对平移，真机长距离移动分步规划 |
| `robo.set_gripper(gripper=-1)` | -1 张开，1 闭合 |
| `robo.finish(status="success", summary="...")` | 报告完成或 stuck，仿真成功仍需环境确认 |

真机任务中，模型提出超过 150 mm 的相对移动时，工作台记录原提议和目标位置，不向控制器发送该指令。若目标在实测工作区内，工作台重新采集 RGB-D 和 TCP，由模型选择下一段短移、重新定位或报告无法继续。每次实际移动后再根据新观测决策，不排队执行剩余位移。

目标越界或位移不足 1 mm 时，工作台也会在下发前反馈原因并请求重新规划。若同一问题在动作执行前反复出现，任务将停止。控制器拒绝、动作中断、失联或回执异常时不自动重试。

策略使用 llama.cpp 多模态服务、Q4_K_M 语言权重和 FP16 视觉投影，关闭思考。定位和区域识别复用 [RUAInfer](https://github.com/RLinf/RUAInfer/tree/243f48a79ceff3caa6114636d30c708df0eb1ba3) 的表面提示、解析器和 FastSAM-x + SigLIP2 前端。CPU 侧 Molmo2-8B 的语言线性层和输出层使用逐输出通道 INT8，视觉部分保留浮点。定位服务不可用时由 Lento 自行指点，回执的 engine 标明实际来源。分割不可用时省略候选区域。点位取腕部配准原始深度或仿真深度的局部中位数，未同步或无可靠深度只返回二维信息。检测点不能直接当作可执行抓取姿态。

单卡版本使用顺序反馈和原有 Fast-RUA 的 LIBERO 仿真控制器。当前范围不含跨机 RLark 并行执行、独立异步 Observer、双臂及移动底座，也不包含论文全部基准复评。

## 在 5090 上安装

沿用现有项目路径。以下命令均在 GPU 网关仓库根目录执行。启动前根据本机实际目录调整示例 unit，并确保与其他服务的显存和内存预算相容。

```bash
set -eu
ROOT=/mnt/disk_2T/wangji
R=$ROOT/projects/lento-runtime
M=$ROOT/models
PY=$ROOT/projects/NexArm-fastRUA/.venv/bin/python
mkdir -p "$R" "$M" "$R/calibration"
export PATH=/usr/local/cuda/bin:$PATH
git clone https://github.com/ggml-org/llama.cpp "$R/llama.cpp-master"
git -C "$R/llama.cpp-master" checkout 6f5774124ce763d9d8bd6dc31a5e6dc5fb17df60
cmake -S "$R/llama.cpp-master" -B "$R/llama.cpp-master/build" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/llama.cpp-master/build" --target llama-server llama-quantize -j12
"$PY" deploy/prepare_lento.py --models "$M" --llama "$R/llama.cpp-master"
```

准备程序使用 aria2 下载固定版本，校验全部 Git blob 和 LFS SHA-256，生成 `Lento-1.0-GGUF`。可传 `--endpoint https://hf-mirror.com` 或在同目录已有 aria2 下载时使用 `--wait`。原始 18 个分片约 55.6 GB，转换期间另需约 75 GB 临时与输出空间。使用 Linux、Python 3.12、CUDA 12.8、PyTorch 2.11、Transformers 5.12.1、safetensors、sentencepiece 和 protobuf。原始快照保留，合并的中间 BF16 GGUF 在成功后清理。

```bash
git clone https://github.com/RLinf/RUAInfer "$R/RUAInfer-main"
git -C "$R/RUAInfer-main" checkout 243f48a79ceff3caa6114636d30c708df0eb1ba3
"$PY" -m pip install --no-deps --target "$R/perception-py" transformers==4.57.1 huggingface-hub==0.36.0
"$PY" deploy/prepare_molmo.py --models "$M"
"$PY" deploy/prepare_regions.py --models "$M"
```

感知服务还需 accelerate、ultralytics、tokenizers、einops 和 torchvision。Molmo2 也可在暂存机上用 `--weights-only` 量化后传输 `Molmo2-8B-INT8`，在 GPU 主机保留模型原始目录下的配置、分词器和已校验的模型代码。校验清单见 `deploy/perception-lock.json`。安装感知依赖时使用独立的模块搜索路径，避免更改原控制台环境。

在 `$R/calibration/` 内分别存放当前设备的 `factory.npz`、`handeye.json` 和 `native.json`，权限 0600。换相机或标定后重新同步三者。验证几何哈希、序列号、分辨率、内参、手眼误差、关节反馈与采集时间。仅在控制台空闲时切换版本。前端构建沿用 nexarm-console 的 Vite 流程，保留原 dist/model 中的机器人资产。

将机器人端 `configs/nexarm.local.json` 中的 `workspace_m` 字段单独保存为 `$R/calibration/workspace.json`，保留字段名和原始米制数值。工作空间重新标定后同步更新此文件。工作台用这份配置提前排除越界目标，机器人端仍独立检查实际位置和完整轨迹。螺丝刀的初始定位点越界时，程序只在同一手柄连通区域内寻找颜色、深度和宽度都有支持的候选点。找不到时显示偏移方向并停止，不能把越界坐标直接截到边界。

```bash
for name in nexarm-lento nexarm-lento-perception; do
  install -m 600 deploy/$name.service.example "$HOME/.config/systemd/user/$name.service"
done
systemctl --user daemon-reload
systemctl --user enable --now nexarm-lento.service nexarm-lento-perception.service
curl -fsS http://127.0.0.1:18885/health
curl -fsS http://127.0.0.1:18886/health
"$PY" -m unittest discover -s tests -p test_lento.py
"$PY" -m unittest discover -s tests -p test_gpu_console.py
systemctl --user restart nexarm-gpu-console.service
```

模型监听回环。主服务按可用显存自动分层，空闲 150 秒后释放模型。若显存被其他作业占用，加载时可能转为 CPU/GPU 混合推理。仿真运行环境沿用 `$ROOT/envs/nexarm-fastrua-libero` 和 `$ROOT/projects/NexArm-fastRUA/.sim/libero/env.sh`。可通过 `LENTO_RUNTIME`、`LENTO_MODELS`、`LENTO_SIM_ROOT` 与 `LIBERO_PYTHON` 适配其他目录。

## 机器人端与验收

在机器人端配套安装同版本的 `nexarm_fastrua/web_gateway.py` 和 `nexarm_fastrua/lento_motion.py`。该网关使用原有 8766 端口，仅接受指定 GPU 主机发出的已认证控制请求。检查本机固件几何、手眼标定、控制模型和工作空间配置，确认控制台空闲后重启 `nexarm-control.service`。串口服务保持不变。再更新 GPU 工作台并刷新网页。换网段时同步更新机器人端对 GPU 来源地址的限制。

Fast-RUA 与 SAM3 共用按需加载的 `nexarm-fastrua-gpu.service`。使用 Lento 前，确认两侧没有活动任务，再释放此服务的显存并重载 Lento。切换回 Fast-RUA 前让 Lento 进入待机。显存不足时混合推理会显著变慢。

访问工作台后依次检查模型状态、相机、仿真预览、推理、停止和历史导出。日志使用 `journalctl --user -u nexarm-lento -u nexarm-lento-perception -u nexarm-gpu-console`。回退时先确认没有活动任务，恢复两个仓库之前的版本及其匹配的 dist/index.html，重启 GPU 网关，关闭新增的两个 Lento 服务。无需重启机器人端串口服务。
