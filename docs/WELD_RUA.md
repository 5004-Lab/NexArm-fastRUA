# Weld-RUA 焊接操作经验研究台

本项目研究操作过程，当前阶段限于视频分析、离线建模和仿真。真实视频用于图像观测及图文监督，仿真配对用于连续动作训练。没有测得真实焊缝质量、机器人的实际焊接轨迹或真实焊工间的迁移效果。

## 按研究问题阅读

| 研究问题 | 输入 | 过程 | 输出与页面 |
| --- | --- | --- | --- |
| 如何表达情境中的动作调整 | 视频、时间片、可选讲解、工作区、标定、同操作者的配对示范 | 筛选可见动作，追踪图像亮区，划分进入、变化、离开三段，计算分段特征差分 | 视频观测图 `#experience`、经验图谱 `#pairs` |
| 如何由经验生成连续动作 | 训练组经验图谱、工件图像、任务指令，训练时另有轨迹和文字标签 | 两层关系图卷积、四个经验向量、Fast-RUA 语言视觉融合、三次样条解码 | 参考轨迹和系数 `#learning`、联合微调 `#training` |
| 如何随执行条件调整动作 | 参考轨迹、接头几何、局部运动反馈、经验特征 | 将局部动作映射到工件坐标，以 PPO 估计残差，逐步记录状态 | 仿真执行轨迹和补偿 `#transfer`、策略曲线 `#residual` |
| 如何评估 | 留出示范、同一版本模型和不同策略的回放 | 对照多路轨迹，计算局部位置及动作特征偏差，按种子分组 | 配对图和逐轨迹明细 `#experiments`、多种子评估 `#comparison` |

打开 `/fastrua/rl/#experiments` 可切换四组留出数据。每组含三个接头的 A、B 两次示范，六图共用坐标范围。选择横向偏差时，先把每次轨迹按自身时长归一化，再计算相同时序位置相对于示范的横向差值。点击子图可看该次示范所有通道。网页提供独立 SVG 与 600 dpi PNG，后者按 7.25 英寸、4350 像素宽输出。导出版采用当前界面的列数，桌面三列两行，窄屏可放大查看。

## 小样本训练

在 `/fastrua/rl/#pilot` 选择运行记录。每次启动训练都在 `09_weld_rua/live/jobs/JOB-<时间戳>/` 单独保存输入、权重、优化日志和评估文件，不覆盖主实验。训练时页面每秒读取当前记录，点击阶段可回看该阶段的数据，点击图文拼图可回到对应视频。

| 阶段 | 训练信号 | 页面数据 |
| --- | --- | --- |
| 视频图文 | 在训练和验证组各选一段全段候选和一段局部候选，按原片隔离。只用两段训练片的画面和描述更新参数 | `captions/text.jsonl` 和校验过的三帧拼图 |
| 轨迹头预训练 | 五名仿真操作者各一对圆弧示范，按操作者划分为三对训练、一对验证、一对留出 | `warmup/epochs.jsonl`，48 轮 |
| Fast-RUA 微调 | 轨迹、配对差分、工具调用、视频描述联合优化。NF4 加载基座，LoRA 秩为 8 | `tune/steps.jsonl` 逐步损失及输入编号，`tune/epochs.jsonl` 逐轮验证 |
| 轨迹生成 | 用验证集选定的模型生成五组 A/B 轨迹 | `tune/all.jsonl`，可按操作者切换并对照仿真示范 |
| 残差 PPO | 在仿真执行中修正参考轨迹，按验证集指标选择策略 | `residual/epochs.jsonl`，80 次更新 |

`#pilotResults` 读取该次运行的 `evaluation.json`。三维图和逐点距离使用工件坐标。局部 ADE 和 P95 根据每条轨迹的局部三维位置偏差和接头长度计算。首次运行的留出集只有一名仿真操作者、两条轨迹，无补偿 ADE 为 0.865 mm，残差补偿后为 0.491 mm，独立轨迹头为 0.489 mm。三者对应不同输出阶段，不能据此推断真实焊工技能迁移效果。

## 数据口径和实验边界

- `WLD-HUMAN-v003` 的筛选前索引有 89 个片段。经 `configs/weld_rua/visual-review-v001.json` 复核后，`WLD-SCREEN-v001` 包含来自 19 个视频来源的 84 个片段。初始状态中 3 个有连续二维候选，2 个有局部候选，16 个仅保留图像证据，63 个待复核。来源和窗口按原片编号及时间戳回查。重提取产生新记录，原清单留存。
- 从 58 个视频片段取帧序列 16%、50%、84% 处的画面形成拼图，训练 44 组，验证 14 组。页面根据训练清单摘要、视频摘要、图像摘要定位输入。弱描述和人工复核讲解分别标识。视频亮区可能受反光、遮挡、相机移动影响。图像时空图的第三轴是时间，禁止解释为深度。没有可靠尺度和位姿注册时，不用二维视频补造三维标签。
- `WLD-SIM-v001` 有 5 个虚拟操作者、3 种几何、每种 4 组 A/B 配对，合计 60 对、120 次示范。按操作者切分 36/12/12 对。先验只取训练组，剔除当前操作者。A 取基准局部变化，B 取配对差分的中位数。支持度来自样本数和离散程度，不能解释为概率。
- 令三个阶段的特征均值为 F前、F中、F后。单次变化为 F中 − (F前 + F后)/2，配对差为变化 B 减变化 A。每次示范包含 81 个采样点，通道为纵向进度、横向位移、法向高度、工作角和前进角。位移按接头长度 L 归一，角度以弧度保存。缺测通道不计损失。输入给模型的经验不读取当前测试示范的动作真值。
- `WLD-RUA-v003` 在 [Fast-RUA](https://roboterax.github.io/Fast-RUA/#abstract) 的 Fast-RUA-4B-SFT 上加入经验向量、秩 8 LoRA 和连续动作头。轨迹由 32 组五维系数和预测时长确定。网页按模型相同的节点向量重建为 641 个绘图点，纵向为 t + 4t(1−t)·曲线修正量。加密绘图不增加观测数。该版共 7 轮，验证选择第 3 轮。
- `WLD-PPO-*-v004` 有四种反馈设置、三个种子，每次 240 次更新。比较使用同模型摘要和同一组留出示范。局部 ADE 为所有时刻三个局部位置分量的欧氏距离按 L 换算后的均值。按验证结果选择更新轮次。带先验策略在种子 81 下的局部 ADE 为 0.232 mm，无补偿为 1.005 mm，参考轨迹自身为 0.208 mm。比较对象不同会改变结论。当前只有一位留出虚拟操作者，随机种子离散性无法代替跨焊工泛化证据。
- 三维执行页面运行的是局部响应仿真器。NexArm 和 UR5 的可达性计算仅供建模筛查，不下发指令。控制台没有机械臂或串口写入接口。UR5 名义几何参考 [Universal Robots DH 参数](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/)。

## 工程位置

| 路径 | 内容 |
| --- | --- |
| `frontend/weld-studio/src` | Vue 研究页面，Plate 和 paper.js 管理绘图规范，SpatialPlot 管理三维投影，ForceGraph 管理力导向布局，publication.js 管理图版导出 |
| `nexarm_fastrua/weld_rua/experience` | 视频筛选、采集计划、单目标记注册、时间序列特征及关系图 |
| `nexarm_fastrua/weld_rua/learning` | 图编码器、Fast-RUA 适配、样条头、联合训练、推理 |
| `nexarm_fastrua/weld_rua/transfer` | 残差 PPO、几何映射及运动学筛查 |
| `nexarm_fastrua/weld_rua/studio` | FastAPI、版本读取、视频工作区、后台训练、仿真状态流 |
| `scripts/run_welding_project.py` | 独立启动入口和早期实验资料接口 |
| `configs/weld_rua/live.json` | 当前视频、模型、策略和数据目录映射 |
| `research/WELD-001` | 私有工作目录。原片索引在 01_sources，分段素材在 04_dataset，研究产物在 09_weld_rua。Git 不保存视频、权重和运行记录 |

## 启动

在仓库根目录执行，建议使用 Python 3.12、Node.js 22.12 或更新版本。已编译的部署包可跳过前端构建。按需安装附加依赖 `.[weld,weld-gpu]` 才能在支持的 CUDA 环境中重新训练视觉语言模型。基础权重由环境变量 `WELD_RUA_BASE` 指向本机 Fast-RUA-4B-SFT 目录。

```sh
python -m pip install -e ".[weld,test]"
npm ci --prefix frontend/weld-studio
npm run build --prefix frontend/weld-studio
npm test --prefix frontend/weld-studio
python -m pytest tests/test_weld_rua.py -q
python scripts/run_welding_project.py --live-root research/WELD-001/09_weld_rua --port 13006
```

浏览器访问 [研究台](http://127.0.0.1:13006/fastrua/rl/#experience)。启动前将私有数据包解压到同一仓库根目录。使用局域网服务时显式指定 `--bind` 和 `--allow-client`，不要在公开网络发布研究数据。省略 `--live-root` 为加载已有早期实验的兼容模式，要求更完整的 01 至 08 研究资料。没有私有数据时，可先运行下方的仿真命令，或用 `python -m nexarm_fastrua.weld_rua demo --out output/weld-demo` 生成独立动作头的离线示例。

## 重建数据和训练

以下是 Linux 终端中创建新版本的示例。训练输出目录使用新名称。视频和权重须另行准备。生成新版本后将 `live.json` 指向同来源、同摘要的一组完整产物。图文训练的输入是已筛选的 `text.jsonl` 和 `images`。从原始清单重筛需要完整的筛选前视频目录，本地精简包只带已选片段。

```sh
R=research/WELD-001/09_weld_rua
python -m nexarm_fastrua.weld_rua plan --out "$R/collection-new"
python -m nexarm_fastrua.weld_rua simulate --out "$R/WLD-SIM-new" --seed 42
python -m nexarm_fastrua.weld_rua train --data "$R/WLD-SIM-new" --out "$R/WLD-CNN-new" --epochs 60
python -m nexarm_fastrua.weld_rua train --data "$R/WLD-SIM-new" --init "$R/WLD-CNN-new" \
  --base "$WELD_RUA_BASE" --device cuda --nf4 --fraction 0.305 --epochs 7 \
  --captions "$R/WLD-SCREEN-v001" --exp-weight 0.5 --action-lr 0.00004 --vlm-scale 0.25 --out "$R/WLD-RUA-new"
python -m nexarm_fastrua.weld_rua predict --data "$R/WLD-SIM-new" --trained "$R/WLD-RUA-new" \
  --base "$WELD_RUA_BASE" --device cuda --out "$R/WLD-RUA-new/all.jsonl"
python -m nexarm_fastrua.weld_rua transfer --predictions "$R/WLD-RUA-new/all.jsonl" \
  --knowledge "$R/WLD-SIM-new" --feedback phase --iterations 240 --seed 81 --out "$R/WLD-PPO-prior-81-new"
```

人工采集时先下载采集表与轨迹表。使用相同焊工、接头、重复号记录 A/B 两次，登记视频时间范围、工件尺度、标记注册与复核人。用 `markers` 从带标记的标定视频测量，用 `import-pairs` 生成独立人工版本。新样本按原片及焊工分组，不把仿真和人工配对混成一个经验库。用 `python -m nexarm_fastrua.weld_rua --help` 查看每个入口。
