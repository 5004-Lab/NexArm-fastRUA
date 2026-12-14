# Lento 1.0 工作台

13005 的 `/fastrua/lento/` 使用 [RLinf/Lento-1.0](https://huggingface.co/RLinf/Lento-1.0/tree/47e7a4fd104a298165e3ac110b15200707e5e108) 权重。导航由本仓库和 [nexarm-console](https://github.com/5004-Lab/nexarm-console/tree/deploy/console-13005) 的 `deploy/console-13005` 分支共同提供。沿用原控制台的登录、Origin 和会话校验。模型、相机图像、标定、密钥和本地日志均不提交。

## 操作

- **真机观测** 显示外部 RGB、D405 深度、腕部 RGB 和模型定位帧。采集观测只读取状态和相机。开始推理会根据当次图像、TCP 与工具回执生成动作建议。此模式遇到运动或夹爪命令时结束并显示预览，不申请控制权。
- **真机执行** 选择快速或完整感知，输入指令，点击“推理并规划”。操作者须在现场检查运动路径、周围人员和桌面净空。核对当前与本步目标 TCP、关节角或夹爪方向后，点击“确认执行本步”才会真实运动。35 秒内未确认自动取消。只允许发起页确认本轮，刷新页面、切换记录或打开旧任务都不能重放动作。停止任务会撤销等待或向机器人端请求停止。网络异常时请现场确认停稳。
- 快速模式使用 Lento 同时决策和定位。完整模式调用分割前端和 Molmo2，服务未就绪时自动降级。实际定位引擎保存在回执中。位置以米为单位，界面换算为毫米。
- **LIBERO 仿真** 可选择 Spatial、Object、Goal、Long 共 40 个任务和种子。先预览初始状态，再运行 1–20 轮。每次动作后从 MuJoCo 重新取图和测量，成功以仿真器为准。停止会取消推理并关闭此任务的独立子进程。
- **运行记录** 保留最近 30 次任务，可回看图像、代码、回执，下载 JSON。推理耗时是本机服务的实测用时，含冷启动。单卡共享环境不保证论文多卡时延。

## 接口与适配范围

真机执行使用 Fast-RUA 的现场监督关节规划器、实际编码器反馈、控制租约与限位检查。每次只批准一个短步或一次夹爪动作。限值取本机步长和 40 mm 的较小值。较远目标分步重观测、重规划、重新确认。提交前复核 RGB-D、关节漂移、供电、控制权和标定签名。机器人端在连续 3 秒收不到工作台执行心跳时请求停止。绝不自动重发提交请求。

通用笛卡尔控制器的 TCP 验证标记和标定范围不做修改。本机仍未完成通用 TCP 标定验收。关节路径检查覆盖已配置的几何，无法检测全部外部障碍。深度复核不能代替现场观察。没有力传感器，夹爪停稳不能证明抓取或投放成功。确认前确保现场停机装置可用。

[RPent Lento](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/libero/lento) 定义了五类原语。本适配器限每轮一个带字面量参数的调用。语法约束与 AST 白名单共同检查输出，不执行生成的 Python。姿态保持不变，平移单位为米，相对位移上限为 0.15 m。

| 原语 | 行为 |
| --- | --- |
| `robo.ground(query="bowl")` | 定位可见表面，返回像素与可用的三维测量 |
| `robo.move_pose(xyz=[0.4,0,0.2])` | 绝对平移 |
| `robo.move_delta(dxyz=[0,0,0.02])` | 相对平移 |
| `robo.set_gripper(gripper=-1)` | -1 张开，1 闭合 |
| `robo.finish(status="success", summary="...")` | 报告完成或 stuck，仿真成功仍需环境确认 |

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

访问工作台后依次检查模型状态、真机采集、仿真预览、单轮推理、停止和历史导出。日志使用 `journalctl --user -u nexarm-lento -u nexarm-lento-perception -u nexarm-gpu-console`。回退时先确认没有活动任务，恢复两个仓库之前的版本及其匹配的 dist/index.html，重启 GPU 网关，关闭新增的两个 Lento 服务。无需重启机器人端串口服务。
