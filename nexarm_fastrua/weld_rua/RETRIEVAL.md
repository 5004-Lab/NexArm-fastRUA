# 按当前操作状态检索示范

研究台入口为 [6.5 经验检索实验](http://10.206.58.217:13006/fastrua/rl/#results/retrieval)。本实验保留原有方向校正和历史策略。模型输出图像平面上 32 个预测点，没有真机接口。

## 数据接口

模块二提供 graph.json、prior.json 以及由片段前缀提取的 frames。使用 WLD-AGENT-1797177770 的既有划分。训练图仅包含 4 个原片的 19 个窗口。验证的 7 个窗口来自另外 3 个原片，其中 5 个来自同一原片。视频哈希不能跨集合。场景语义为自动提取，未按专家标注校验。检索排除与查询同源的全部示范。验证查询只读取前 32 点、对应时间、画面尺寸和前缀内图像，源哈希仅用于排除同源记录。

- learning/state_retrieval.py 处理运动坐标、状态后验、路径检索、频谱变换和指标。
- learning/retrieval_cache.py 缓存原有视觉语言模型末层之前的冻结特征。各组共用图像及固定指令。更改模型、提示词、图版本或帧后重建缓存。
- learning/retrieval_policy.py 在第 32 层 Q、V 投影上加入秩 8 的 LoRA。联合更新历史编码、图条件投影和连续动作解码器。以相同初始化种子和批次独立重训三个条件。
- learning/retrieval_inference.py 可重新载入每份权重做盲回放，或接入单个外部观测。
- frontend/weld-studio/src/RetrievalStudy.vue 读取两轮训练产物。retrieval.js 先计算每个种子的均值，再计算跨种子的均值和样本标准差。原片等权模式下先计算同片均值。

## 两种检索方法

训练路径存储动作语义、隐状态驻留及转移、后续局部动作。以标准化运动特征、状态分布和转移相似性评分，再按 0.7 状态评分和 0.3 邻域投票选取前三名。V1 使用尺度归一化的局部位移加权参考。V2 额外将训练示范的幅频、低速占比、速度作为路径属性，按观测时长重映射谱幅，保留当前前缀相位。图向量进入末层注意力，动作参考进入逐点查询和门控残差。未使用验证后缀构造检索输入。

真实图谱保留路径，打乱图谱在原片内将键与完整路径错配，无图谱将三个图向量和参考动作同时置零。每组训练 20 轮，批大小 5，配对种子为 17、29、42、73、101。AdamW 对 LoRA 使用 1e-4，对其余可学习参数使用 4e-4，余弦衰减。最终权重固定取末轮。训练损失包括位置、终点、去趋势横移标准差、频谱和可微低速占比。训练代理与报告指标分开计算。

## 复现

在 5090 的项目根目录使用已有 Python 环境。新实验请使用新目录，避免改写已发布的记录。下列命令复用一次冻结编码。

```bash
P=research/WELD-001/09_weld_rua/.web/bin/python
A=WLD-AGENT-1797177770
T=$(mktemp -d)
M=nexarm_fastrua.weld_rua.learning
mkdir "$T/v1" "$T/v2"
"$P" -m "$M.retrieval_cache" "$A" "$T/v1/frozen.pt"
cp "$T/v1/frozen.pt" "$T/v2/frozen.pt"
"$P" -m "$M.retrieval_policy" "$A" "$T/v1"
"$P" -m "$M.retrieval_policy" "$A" "$T/v2" --rhythm
for v in v1 v2
do
  "$P" -m "$M.retrieval_inference" "$T/$v" --out "$T/$v/replay.json"
done
```

外部观测提供一帧前缀图像和 JSON。xy 为恰好 32 对按原图宽高归一化的坐标，times 为 32 个严格递增的时间戳（秒）。可选 sha256 为原片哈希，已在训练库中的视频须提供它以排除同源记录。

```bash
L=research/WELD-001/09_weld_rua/live/audits
"$P" -m "$M.retrieval_inference" "$L/retrieval-v2" --arm real --seed 42 --frame frame.jpg --observed prefix.json --out forecast.json
```

5090 的原始运行目录位于上述 L 下的 retrieval-v1 和 retrieval-v2。每个目录保存 frozen.pt、15 份适配参数、results.json、replay.json 和训练日志。前端重新构建后执行下列命令同步已核对的数据。只公开实验指标、轨迹及路径记录，模型权重留在研究目录。

```bash
WEB=nexarm_fastrua/web/studio/static/state-retrieval
mkdir -p "$WEB"
for v in v1 v2
do
  "$P" -m "$M.retrieval_report" "$L/retrieval-$v" "$WEB/$v-eval.json"
done
```

固定权重后保留同一检索列表，分别移除三条图路径向量或逐点动作参考，再同时关闭二者。V2 按窗口平均的频率误差依次为 0.21576、0.22328、0.22740 Hz，正常输入为 0.20046 Hz。动作参考也使用了图谱，单通道干预测量各输入对解码器的作用。

## 观察范围

位置误差使用图像宽高分别归一化的坐标。横移按观测主轴的法向投影，去掉线性漂移后取四分位距，以画面对角线的百分比表示。频率为平滑横向速度去噪后的换向次数除以两倍持续时间。停留为速度不高于观测中位数的 48% 时累计的秒数，阈值下限 0.0001 个画面对角线每秒。错时率为低速判定不同的时长占比。仅用二维跟踪轨迹，不能推断实际过程质量。

V2 真实图谱的窗口平均频率误差为 0.20046 Hz，无图为 0.24150 Hz，打乱为 0.21230 Hz。与打乱相比仅在 2 个种子上占优，按原片等权差距缩小到 0.00070 Hz。模型确实读取检索信息，尚不能断定语义关系独立有效。原因包括训练节律标签单一、同源内打乱保留相近操作，以及图路径和参考动作同时干预。V2 根据首轮验证观察调整过，未设置额外独立测试集。
