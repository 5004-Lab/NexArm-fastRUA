# Weld-RUA 焊接操作经验研究台

研究台按经验提炼、经验学习和经验迁移组织。实验评估独立展示。三维执行使用仿真，不连接机械臂。

| 入口 | 输入 | 可跟踪的过程及输出 |
| --- | --- | --- |
| 基于时序模式发现的操作经验表征方法 | 焊接视频、时间戳、专家讲解 | [操作事件时序定位](http://127.0.0.1:13006/fastrua/rl/#experience)、[运动轨迹分解](http://127.0.0.1:13006/fastrua/rl/#detect)、[操作经验图谱构建](http://127.0.0.1:13006/fastrua/rl/#net) |
| 基于关系图嵌入的连续轨迹生成方法 | 当前模型对应的图文、操作特征和示范轨迹 | [操作经验关系编码](http://127.0.0.1:13006/fastrua/rl/#encoding)、[Fast-RUA 联合微调](http://127.0.0.1:13006/fastrua/rl/#training)、[连续轨迹样条解码](http://127.0.0.1:13006/fastrua/rl/#learning) |
| 基于残差强化学习的操作技能迁移方法 | 参考轨迹、目标几何、运动状态 | [工件坐标重定向](http://127.0.0.1:13006/fastrua/rl/#transfer)、[残差策略优化](http://127.0.0.1:13006/fastrua/rl/#residual)、[三维轨迹误差分析](http://127.0.0.1:13006/fastrua/rl/#execution) |
| [实验结果](http://127.0.0.1:13006/fastrua/rl/#results) | 已完成的模型和策略记录 | 视频轨迹预测、留出工况评估、策略对照、小样本评估 |

三维轨迹误差分析只读取 `live/simulations/` 的历史记录。切换页面和工件几何不会运行新仿真。工件坐标重定向展示参考轨迹的几何映射，不能作为真机实测结果。

顶部“训练追踪”进入小样本记录。运行中的任务从日志更新进度，完成后可按版本查阅。历史训练使用当时的图文和仿真配对示范。新的视频经验图谱单独保存，更新经验库不会重训模型或改写已完成的实验。只做视频提炼时无需配对。

完整研究目录由 `configs/weld_rua/live.json` 指定示范、模型和策略版本。使用数据包时，将 `research/WELD-001` 解压到项目根目录下，保留 `06_evaluation`、`07_figures` 和 `09_weld_rua`。空目录只提供视频分析，需加载已有示范和对应的模型产物才能回看训练和迁移。

## 教学原片目录

在研究台主机上为本机已有的 MP4 目录建立只读索引。进入[焊接教学](http://127.0.0.1:13006/fastrua/rl/#teaching)后，可按子目录、标题、分析状态筛选。选中视频后点击“自动分析”或框选工作区。目录入库不会触发全量分析或训练。

```sh
python -m nexarm_fastrua.weld_rua.studio.teaching research/WELD-001/01_sources/焊接教学 --root research/WELD-001/09_weld_rua
```

目录可以是指向数据盘的链接。新增文件后重新执行命令并刷新网页。可传入 `--manifest` 指定 JSONL 清单，每行包含相对路径 `path`、字节数 `size` 和 `sha256`。服务按内容摘要定位原片，分析时读取原文件。索引及非 H.264 原片的播放副本写入 `--root` 下的 `live/teaching/`。文本和播放列表保留在源目录，不列为视频。

## 自动视频理解

“操作事件时序定位”按视频时间戳显示画面、字幕和原声。点击任一时段即可回放，导出 JSON 保留原片摘要、采样时间、模型版本和各路证据。打开视频会优先安排该条，未打开的视频由常驻进程自动处理。原片可经 `?clip=<视频ID>#teaching` 直接定位。

模型目录默认为 `research/WELD-001/00_protocol/models`。视觉进程读取该目录下的 `Qwen3-VL-4B-Instruct` 权重，以实际帧时间戳采样，按镜头变化切段，每段最长约 8 秒。语音进程用 `silero_vad.onnx` 定位人声，用 `sensevoice/model.int8.onnx` 和 `sensevoice/tokens.txt` 识别讲解。字幕进程独立识别下方字幕区，每秒采样两次。汇总时优先显示置信度达标的字幕，其余时段显示同期转写。原始识别记录分别保留，字幕和语音不能单独证明画面存在人工操作。

安装语音和字幕进程依赖 `sherpa-onnx==2.0.4` 和 `rapidocr_onnxruntime==1.4.4`。三个进程在同一项目目录启动，可用 `--root` 和 `--models` 指定数据根目录及模型目录。

```sh
python -m nexarm_fastrua.weld_rua.studio.scene_worker video
python -m nexarm_fastrua.weld_rua.studio.scene_worker audio
python -m nexarm_fastrua.weld_rua.studio.scene_worker subtitles
```

后台结果按视频摘要写入 `live/scenes/<版本>/`。轨迹提取时复用已完成的时序解读。模型结果不写入专家审核记录，不自动纳入训练。视觉进程在显存不足时等待，训练时让出显存。

## 使用

打开 [研究台](http://127.0.0.1:13006/fastrua/rl/#experience)，选择“批量导入并分析”。支持 MP4、MOV、AVI、MKV 和 WebM。每个文件单独显示导入结果。目录中的文件可以使用命令行递归导入。

```sh
python -m pip install -e ".[weld-video,training]"
npm ci --prefix frontend/weld-studio
npm run build --prefix frontend/weld-studio
export WELD_RUA_BASE=/path/to/Fast-RUA-4B-SFT
python scripts/run_welding_project.py --live-root research/WELD-001/09_weld_rua --port 13006
```

已有编译资源的部署包可跳过 npm。模型目录需包含处理器、分词器、配置及完整的 `model.safetensors`。推理使用本地权重，不向外部 API 发送视频。部署环境使用 PyTorch 2.11、Transformers 5.14.1、PyAV 18 和 bitsandbytes 0.50。无权重时仍可回看已有版本或提取二维轨迹，新增视频会标明缺少模型解读。

```sh
python -m nexarm_fastrua.weld_rua.discover --root research/WELD-001/09_weld_rua --base /path/to/Fast-RUA-4B-SFT /path/to/videos /path/to/another.mp4
```

命令行和网页共享同一套算法。命令行省略视频路径可重新分析当前库。使用空目录作为 `--root` 可建立独立库。命令行输出进度、逐文件回执及结果文件路径。单个文件损坏会记录错误并继续下一个文件。

## 从画面到经验

| 步骤 | 方法 | 可核对的输出 |
| --- | --- | --- |
| 01 示范视频 | 文件内容哈希去重，按帧显示时间保存浏览用视频，保留原始字节 | 文件编号、可播放画面、可调整的跟踪区域 |
| 02 时序解读 | Fast-RUA-4B-SFT 接收连续视频帧和相对时间信息。每个窗口 4 秒，目标采样率 4 Hz，保留尾段。模型看不到文件名、标题或人工讲解 | 片段时间、原片时间、采样时刻、人员可见性、活动类型、画面描述和解读失败原因 |
| 03 工作点跟踪 | 全幅及分区搜索紧凑亮区，估计背景光流，按连续性和信噪比择优。可在视频上重新框选。位移不足或跟踪跳变时不跨缺口拟合 | 候选亮区、逐帧二维坐标、校正序列、测量时段、像素位移和时空曲线 |
| 04 动作基元 | 按连续观测段归一化，两轴分段线性拟合共享断点。动态规划在拟合损失和新增断点代价之间取舍 | 每段起止时刻、相对推进速率、横向范围、低速占比和曲线 |
| 05 跨视频模式 | 只纳入时间重叠且模型同时判断人员可见、正在操作的基元。用四分位距缩放和完全链接层次聚类，按轮廓系数选切分。至少三个可用基元，并且同簇需来自至少两部不同原片 | 成员、代表基元、按原片先求中位数再跨原片汇总的特征。单个视频可以只输出观测和基元 |
| 06 操作经验图谱 | 用区间重叠关联模型解读、人工讲解与基元。按时间连接同一连续轨迹的相邻基元，再连接候选模式和统计量 | 可点击的片段子图、全量图谱、版本差异及原片定位 |

点击解读或基元可从该时刻播放。图谱中点选节点查看文字，再点“定位”回看画面。点击“更新经验库”重新聚类。已有库的历史筛选结果默认纳入连续和局部候选，在其他片段上点“自动分析”也会加入。用户新导入的视频全部进入分析。

### 证据的含义

- 模型可以描述可见变化，遇到无法解析的输出会缩短要求重读一次。人员可见性和动作类别是模型判断，存在误判。模型不转录音频，只有人工提交的内容才进入专家讲解。
- 观测点是图像亮区的代理位置，可能受飞溅、弧光和镜头运动影响。u 向右、v 向下，单位为跟踪图像像素。曲线的第三轴为时间。没有尺度和深度信息时不能据此推断毫米坐标、焊枪姿态或焊缝质量。
- 相对推进速率按整个连续段的平均推进速率归一，横向范围按该段净位移归一，低速占比统计绝对相对推进速率低于 0.25 的观测点。特征属于画面运动指标。
- 重复动作只作为待复核的经验候选。不同文件的哈希不能证明焊工身份不同，同一原片重新剪辑或转码后还需检查来源。同一时段出现的现象和动作不构成因果证据。不会将模型生成的文字直接当作工艺指令或专家训练标签。

## 文件和版本

相对于 `--root` 的目录如下。

| 目录 | 用途 |
| --- | --- |
| `live/library/WLD-VID-<哈希>/` | 原始文件 original.bin、浏览视频 video.mp4、索引 record.json |
| `live/interpret/<模型配置哈希>/` | 权重指纹、提示词、采样参数和逐视频时序解读。BF16 优先，显存紧张时可用 NF4，CPU 路径使用 FP32。不同精度分别存档 |
| `live/observations/` | 按文件、工作区、固定镜头标记和跟踪版本缓存二维观测 |
| `live/notes/<视频编号>/` | 按时段和阶段保留专家讲解修订记录 |
| `live/jobs/JOB-<时间戳>/discovery.json` | 本次分析完整结果和父版本。clips 保存视频及原片标识、windows、intervals 和 segments。patterns 保存模式和成员。graph 保存节点和有向边。changes 记录节点增删改和边数变化 |

重复导入相同文件不增加证据权重。全库更新会重新计算模式，成员改变时模式编号随之改变。仅在写入完整结果后发布新版本，旧版本仍可读取。若模型暂时不可用，同一文件已有的解读会显示来源版本。图谱只连接有内容的解读。失败项、未跟踪到的片段和未聚类的基元均有独立记录。

## 源码

- `nexarm_fastrua/weld_rua/discover.py` 提供批处理入口。
- `nexarm_fastrua/weld_rua/studio/` 下的 media.py、interpret.py、tracking.py 和 discovery.py 分别负责导入、视频推理、图像跟踪、时间关联及图谱更新。api.py、jobs.py 和 records.py 负责服务、进度及版本读取。
- `frontend/weld-studio/src/` 下的 App.vue、Video.vue、Patterns.vue 和 ForceGraph.vue 负责导入、时间轴、跨视频比较及可追溯图谱。
- `tests/test_weld_discovery.py` 覆盖变帧率、去重、无效素材、证据区间、独立来源及版本更新。
