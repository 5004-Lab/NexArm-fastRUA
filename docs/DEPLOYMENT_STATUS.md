# 部署与验收记录

日期：2026-12-10（Asia/Shanghai）。本文件区分软件部署、真实观测和物理抓取；未完成项不记为通过。

## 已验证

- 两台服务器 SSH 可连接；机器人为 aarch64 Ubuntu，已有 NexArm 控制台。
- GPU 实测型号为 NVIDIA GeForce RTX 5090 D v2，显存 24,455 MiB，驱动 595.84；部署前另有约 4 GB 显存被既有服务占用。
- GPU 项目：`/mnt/disk_2T/wangji/projects/NexArm-fastRUA`；模型存储于 `/mnt/disk_2T/wangji/models/`。
- 机器人项目：`/home/ztl/NexArm-fastRUA`。独立虚拟环境，不替换原控制台服务。
- GPU 使用 PyTorch `2.11.0+cu128`、Transformers `5.12.1`；SAM3 和 Fast-RUA 权重通过 ModelScope 官方镜像获取并核验 SHA-256。
- `nexarm-fastrua-tunnel.service` 使用受限专用 SSH 公钥转发本地 `18880`，不保存登录密码。
- 三路真实 RGB 均为 640×480：D405、腕部、第三人称；D405 原始 Z16 已解码，深度比例约 `0.0001 m/unit`。
- 两台 Linux 主机测试均通过，包含隔离 Python 会话持久变量、机器人调用分发及网络访问受限测试。最终测试数量及模型推理实测补充于下文。

## 实机尚未通过的条件

实际读取控制台曾持续报告 `power_ok=false`、电压约 `4.2 V`，即使现场反馈电源已恢复，软件读数尚未正常。现有控制台的准入范围为 9–12.6 V；本项目未修改或绕过该检查。

首次检查时 D405 朝向工位外，原始深度中位数约 3 m，未形成可用于目标抓取的 RGB-D 视野。第三人称 RGB 能观察到黄色螺丝刀、白色支架和绿色容器。相机重新固定后必须重新标定。

未找到可直接沿用的相机到 NexArm 基座外参，工具点核验、实测工作区和桌高也未提供。默认配置保持为空，`doctor` 明确报告这些缺项。标定步骤见 [CALIBRATION.md](CALIBRATION.md)。

**当前不能声称已完成自主抓取、放置或论文成功率复现。** 本任务未将预览、单元测试、模型自述或仿真分数记为真实成功。

## 性能和模型边界

默认模型是官方 Fast-RUA-4B-SFT，并非论文主模型 27B-Real。使用 Transformers BF16 和 SAM3 文本分割服务，不启用 DFlash2。论文 27B 的成功率和小于 1 秒延迟不适用于此配置；实际延迟应读取 `.runs/` 记录。

本次部署没有重跑 SFT/GRPO，未训练新的 NexArm 权重。模型训练、量化和 NexArm 迁移成功率需要独立实验。由于机器人关节数量、夹爪与相机布置不同，不能假设原 Franka 策略可直接取得相同结果。
