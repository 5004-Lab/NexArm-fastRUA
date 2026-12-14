# 操作轨迹的跨方法评估

第 6.11 节沿用 [空间推进预测](INTENT.md) 的窗口、观测和训练原片划分。教学集来自视频亮区跟踪，先导集为 7 个首帧光流窗口。两者分别报告。已有测试集曾用于多轮分析，本轮属于复验。

## 复现

在项目根目录使用第 6.10 节的环境及数据。保留第 6.9 节的记忆文件和第 6.10 节的逐窗输出。安装 chronos-forecasting 3.0.0 至单独目录，按 [Chronos-2 官方仓库](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c) 的版本将 config.json 和 model.safetensors 放在下述 C/chronos-2。权重文件在加载前校验 SHA-256。使用已有的 RAFT-small、视频库、PyAV、OpenCV、Torch 和 torchvision。

```bash
W=research/WELD-001/09_weld_rua
L=$W/live
I=$L/audits/teaching-intent-01
Q=$L/audits/teaching-audit-01
C=$Q/external
P=$W/.web/bin/python
M=nexarm_fastrua.weld_rua.learning
mkdir -p "$C/chronos-2"
"$P" -m pip install --target "$C/lib" chronos-forecasting==3.0.0
export PYTHONPATH="$C/lib:." HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -m "$M.observation_audit" "$L" "$Q" research/WELD-001/00_protocol/models
"$P" -m "$M.motion_bench" "$L" "$I" "$Q"
"$P" -m "$M.motion_report" "$L" "$I" "$Q"
```

构建 frontend/weld-studio 后，发布 Q/public 中的文件到 nexarm_fastrua/web/studio/static/teaching-audit-01/。模型权重、日志及逐窗预测见 motion.zip。原片、外部模型和旧版意图模型权重不随该文件分发。旧版分支复用第 6.10 节五种子结果。

## 基准设置

- 32 点历史。整段预测一次输出 32 点。反馈预测每次输出 4 点，段间读取最新观测。每次只查询已结束的历史片段，不使用后续观测来对齐波形。
- 恒速、末点保持和恒速状态卡尔曼滤波。按单位采样间隔建模，滤波噪声比取验证集 ADE 最小的配置。
- [DLinear](https://arxiv.org/abs/2205.13504) 和 [PatchTST](https://arxiv.org/abs/2211.14730) 根据本任务短序列适配。对历史逐通道标准化，使用相同的 ADE 损失、36 个训练轮次及五个种子，按验证集 ADE 选择权重。每个时域训练集内使用全部有效截点。集成后在同一组评估点计算指标。
- [Chronos-2](https://arxiv.org/abs/2510.15821) 使用原始预训练权重，关闭跨样本学习。两条位置通道同组，输出取预测中位数。论文的领先结论限于所报告的通用时序基准。
- audit_memory.py 按时域在两个时序模型中以验证集 ADE 选先验，再和上版意图模型融合。以最近四步速度和预测段净位移检索同一条历史轨迹的四步动作。检索值扣除起止点的线性趋势，恢复局部位移变化。停留段不叠加残差。两个时域分别评估 99 组系数，要求验证集 ADE 和段末误差在各自最优值的 103% 范围内，再最大化三类阶段的宏 F1。分段模式中意图位移的系数为零，意图模型只控制阶段门控。报告无图谱、时序错配、去段内变化、去停留门控、去先验和更换先验等对照。不把整体改进归因于图谱。

## 参照边界

[RAFT](https://arxiv.org/abs/2003.12039) 计算像素对应。首帧由已有定位模型指定发光中心。每个后续点重新估计从首帧到该帧的位移，再反向估计到首帧的位移，报告起点和回返位置的距离。起点敏感度比较四个 3 px 扰动下的最大位移差。单位均为最长边 512 像素的解码图像坐标。背景匹配需排除前景和边缘文字，至少 12 个内点且内点率达到 60%，空间覆盖不足时输出缺失。残差大提示对应关系不稳定，残差小同样可能跟踪到了错误的物体。没有按残差删除窗口。

真实操作轨迹需定义工具上的固定物理点，以独立标记、标定相机或同步位姿记录给出位置和可见性。参阅 [TAP-Vid](https://arxiv.org/abs/2211.03726)。首帧亮区光流无法单独验证相对工件的三维位置。图像尺度的误差不折算成毫米，也不用于判定焊接质量。
