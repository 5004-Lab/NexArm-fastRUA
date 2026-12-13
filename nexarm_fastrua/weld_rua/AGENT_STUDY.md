# Weld-RUA 的多模态取证、经验图谱和连续动作实验

本研究检验教学视频中一段图像运动能否帮助预测同一时窗后续的二维位置。入口为研究台的 `#overview`、`#literature`、`#dataset`、`#techniques/analysis`、`#net/analysis`、`#training/analysis` 和 `#results/analysis`。三章正文均设方法、原理、结果三个子页。

## 数据边界

使用固定的 7 部教学原片、35 个候选窗及原有分区。导入只读取媒体标识及摘要、时间窗、语音、字幕、编号和用途。旧标签、旧轨迹和旧评分不作为新模型输入。训练 20 窗、验证 8 窗。另有 2 个待复核窗和 5 个剔除窗用于审计。训练和验证原片哈希互斥。分区沿用历史实验，不能据此评价全片检出率。每一窗内的选段观察过完整候选时段，属于离线预测。

| 步骤 | 代码 | 主要产物 |
| --- | --- | --- |
| 取证和复核 | `experience/agent.py` | 视频显示时间、初判与工具视野、首帧点、64 个归一化光流观测、复核意见和引文 |
| 语言审校 | `experience/semantic_graph.py` | 原始观察、分区词表迭代、意图假设、带片段编号的边、训练图 |
| 策略学习 | `learning/graph_vla.py` | LoRA、动作查询头、逐步 Loss、每轮预测、重新加载后的核验 |
| 实验服务 | `studio/agent_runs.py` 和 `studio/jobs.py` | 图版本绑定、两组实验串行执行、逐轮对照 |

Qwen3-VL 选择窗内的时段及全幅或局部复看工具。独立的首帧空间查询指定 RAFT-Small 追踪点。复核读取 10 幅复看帧、16 个位置和有时间戳的讲解。语言审校逐批处理同分区证据，更新实体名称。节点语义由模型给出，关系类型由实验图结构定义，意图不代表已证实的工艺因果。模型可能误解引用，遮挡、曝光和镜头运动也可能使点漂移。

## 在服务器复现

在项目根目录使用具备 CUDA 的研究台 Python。本次环境为 RTX 5090 D v2、torch 2.11.0+cu128、torchvision 0.26.0+cu128、transformers 5.14.1、peft 0.20.0 和 av 18.0.0。设置 `WELD_RUA_BASE` 指向本地 Fast-RUA-4B-SFT。将 Qwen3-VL-4B-Instruct 目录和 torchvision 的 `raft_small_C_T_V2-01064c6d.pth` 放在 `research/WELD-001/00_protocol/models/`。需要本机已有媒体索引、原片和候选窗清单。原片、文稿、模型权重均留在数据服务器。

在“原生注意力下的策略学习”的结果页勾选“重新取证建图”，或使用以下命令。切换旧实验可复查当时的图。仅重训时使用对应的已有 AGENT 编号，略过第一条 Python 命令。

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
SOURCE=WLD-AGENT-1797158448
STAMP=$(date +%s%N)
AGENT=WLD-AGENT-$STAMP
RUN=WLD-VLA-$STAMP
python -m nexarm_fastrua.weld_rua.experience.agent "$SOURCE" "$AGENT" &&
python -m nexarm_fastrua.weld_rua.learning.graph_vla "$AGENT" "$RUN" --epochs 8 &&
python -m nexarm_fastrua.weld_rua.learning.graph_vla "$AGENT" "$RUN" --epochs 8 --control
```

所有实验文件位于 `research/WELD-001/09_weld_rua/live/`。首次导入也可以使用 `video-runs` 下含 dataset.json 的 WLD-VIDEO 编号。后续从 `agent-runs/<AGENT>/dataset.json` 读取相同清单。完整语义图、训练图分别为 graph.json 和 prior.json。策略记录位于 `policy-runs/<RUN>`，独立无图模型位于其 control 子目录。各自保留 state.json、predictions-N.json、adapter 和 queries.pt。页面读取 `research/live/agent-study`，参数 id 固定运行编号，part 可取 state、graph 或 predictions，epoch 选择已提交的轮次。

## 评价协议

训练时去掉当前窗的语义路径，同一训练分区共享实体词表。验证时只读训练路径。使用实际有向关系恢复手法、情境、动作、意图四元组，经原生分词器和第 16 帧图像共同编码。在基座第 27 层输入处接入 32 个历史位置和 32 个时间查询。对第 27、31 层的 Q/V 训练秩 8 的 LoRA。AdamW 学习率分别为 0.00008（LoRA）、0.00025（动作头），批量 1，种子 42。监督为后段 32 个归一化位置的坐标均方误差。

图条件实验和独立无图实验各训练 8 轮，各 160 步。推理去图使用图条件模型权重，路径文本及其占用的上下文长度同时改变。末点持有在每个时刻直接输出第 32 个观测位置。ADE 为所有后段时刻的平均位置欧氏距离，FDE 只取终点。可用 graph.json 中的 xy[32:] 和每轮的 pred、off、independent 复算。独立预测字段由服务按轮次和样本编号合并。

精定位版 WLD-AGENT-1797158448 复用前一版对八帧概览的工具选择，重新执行首帧定位、光流、复核及建图。最终有 92 个分区节点、175 条带出处的关系。WLD-VLA-1797158448 第 8 轮在同一批验证窗上的结果如下。

| 设置 | ADE | FDE |
| --- | ---: | ---: |
| 图条件 | 0.07923 | 0.09347 |
| 独立无图 | 0.08759 | 0.07436 |
| 推理去图 | 0.09878 | 0.08092 |
| 末点持有 | 0.08543 | 0.06689 |

图条件 ADE 仅在 1 个窗优于末点持有，在 2 个窗优于独立无图。窗口 07-0246-005 对总体均值影响很大。验证窗仅来自 3 部原片，无独立测试集。各版跟踪点不同，不跨版本比较误差。未获得独立人工轨迹、手法真值或机器人标定，结果只支持图像域的小样本可行性分析。训练与复算均不向设备发送指令。
