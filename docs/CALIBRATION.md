# NexArm 实机标定

配置文件默认不给出虚构坐标。相机移动、工位改变、工具点改变或分辨率改变后，原标定失效。

## 真机网页工作台

从「Fast-RUA 真机」右侧的「标定工作台」打开标定页。可在页内点动 J1–J5、观察实时相机、采集棋盘、排除坏样本并计算报告。每次采集都保存于独立会话，图像、编码器、原始深度与历次计算可一并下载。网页标定使用 CPU，无需启动 Fast-RUA 或 SAM3 推理服务。

- **腕部手眼**固定棋盘，让 D405 随机械臂运动。采集至少 12 个不同姿态，并覆盖两个以上旋转方向。报告给出 `T_mount_camera`、留出姿态角点误差与旋转误差。
- **外部相机**固定外部 RGB 相机，将棋盘刚性安装到末端。采集至少 12 个有远近、倾斜和位置变化的姿态。报告记录独立的 RGB 内参与 `T_base_camera`，并验证留出姿态的重投影和三维一致性。
- **D405 RGB-D**采集至少 3 个有不同距离的棋盘样本，距离跨度至少 50 mm。报告记录原始深度角点有效比例、三维误差 P95 和轴向偏差，用于检验当前相机的工厂几何。

会话保存在 `.runs/calibration/`。计算结果可在网页查看和下载。生产抓放继续使用 `configs/nexarm.local.json` 配置的标定文件，确认独立现场精度后可按下文更新配置。

## 1. 先检查工位

在原控制台确认串口反馈连续更新、`power_ok=true`、供电处于控制器允许范围、机械臂无卡滞。现场人员准备急停。`doctor` 只读取状态和画面，不启用控制。

确认 D405 的实际安装方式，使抓取区域位于其有效深度范围内。不要对腕部运动相机套用固定外参。本工位已确认 D405 在腕部，采用下述手眼流程。检查 RGB 与深度对齐，使用原始 Z16，并检查目标表面是否反光、透明或深度缺失。

## 2. 本工位：腕部 D405 手眼标定

用户提供棋盘为 7×9 个方格、6×8 个内角点。最新实测连续 5 格 **120 mm**，因此单格为 **24 mm**；替代先前按单格口头估计的 25 mm。用户确认棋盘在全部采集和复核期间未移动。原 PDF 的页面大小不能代表打印后的格长。

### 出厂彩色/深度几何

原控制台输出的 `intrinsics` 属于原生深度图，不能直接用于 RGB。此台 D405 彩色与深度焦距、主点和畸变模型不同。先用已安装 SDK 读取工厂标定，生成 SDK 投影/反投影映射，不打开或占用新的采集流：

```bash
cd /home/ztl/NexArm-fastRUA
/home/ztl/nexarm-console/.venv/bin/python scripts/export_realsense_geometry.py \
  --serial 352122273439 --output configs/d405-factory.local.npz
```

在本地配置中设 `realsense_geometry` 为 `d405-factory.local.npz`，`camera_mount` 为 `wrist`，`console_source` 为 `/home/ztl/nexarm-console`。运行时使用校正 RGB 和重投影到同一光学坐标系的实测深度；深度缺失不填补。几何文件按序列号、分辨率和源内参绑定。

### 多姿态采集

棋盘固定，操作原控制台调整机械臂；采集程序不发送运动命令。每次停稳、整盘可见后保存。覆盖至少两个独立旋转方向，建议 16–20 个姿态；加入腕部 J5 的变化可帮助区分相机安装在 J5 之前还是之后。避免绕相机光轴转动超过 90°，防止无标记对称棋盘的角点原点翻转。

```bash
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json handeye-capture \
  --columns 6 --rows 8 --square-mm 24 --count 16 --seconds 1200 \
  --output .runs/handeye-session-001
```

需要追加时，棋盘保持原位，使用相同目录加 `--resume --count 20`。若棋盘被移动，开始新的目录，不能合并为同一个静止棋盘会话。

每个样本同时保存原始深度来源、校正 RGB、角点编号、棋盘到相机位姿、编码器反馈、候选安装连杆到基座变换，以及机器人模型和相机几何文件哈希。腕部反馈在图像采集前后都须稳定，时间戳须落在读取区间内或最多相差一个反馈间隔。

### 求解与验证

本机原控制台的近似舵机换算与原生固件反馈不一致，不能直接把其 URDF 位姿用于生产标定。已提供 `read_firmware_geometry.py`（仅允许指令 6/64/66）、`build_native_geometry_profile.py` 和 `convert_handeye_native.py`。先保存实际几何参数与每个已采集姿态的无运动 FK 回复，再构建原生模型并派生样本，原始样本不覆盖：

```bash
.venv/bin/python scripts/build_native_geometry_profile.py \
  --samples .runs/handeye-session-001/samples.json \
  --parameters-audit .runs/handeye-session-001/firmware-readonly-audit.json \
  --fk-audit .runs/handeye-session-001/firmware-fk-16-validation.json \
  --output configs/native-geometry.local.json
.venv/bin/python scripts/convert_handeye_native.py \
  --samples .runs/handeye-session-001/samples.json \
  --native-geometry configs/native-geometry.local.json \
  --output .runs/handeye-session-001/samples-native.json
```

在配置中选择 `kinematics_backend: "firmware"` 与该 `native_geometry` 文件。已有导出文件的机器使用新的输出名，保留原记录。原生参数依本机固件读取，不套用其他机器人数据。

```bash
.venv/bin/nexarm-fastrua handeye-solve \
  --samples .runs/handeye-session-001/samples-native.json --mount-link firmware_tcp \
  --output configs/d405-handeye.local.json
```

使用 [OpenCV 手眼标定接口](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 的 Park 方法求 `T_mount_camera`；需要时仅在训练姿态上优化手眼和棋盘位姿。至少 12 个总姿态、8 个拟合姿态和 3 个独立验证姿态；验证中棋盘角点一致性最大误差须不超过 5 mm，旋转误差须不超过 2°。本机实测安装连杆为滚转之后的 `firmware_tcp`。

通过后在配置中填写该标定文件。每一帧使用 `T_base_mount(q) @ T_mount_camera`，不复用上一姿态的固定外参。改变相机安装、URDF、舵机零位、工位模型或几何文件后须重新标定。数值一致性仍不能代替现场工具点和目标位置验收。

## 3. 独立固定相机的替代标定方式

### 使用棋盘格采集

先确认相机是否随手臂运动：独立支架上的相机可用固定外参；腕部相机必须做手眼标定并在每帧使用实测关节姿态更新外参，当前默认固定相机配置不能直接套用。

测量小方格实际边长，填写内角点的列数和行数（不是黑白方格数）。将棋盘完整放入 D405 视野并保持稳定。以下数字仅示例，运行时必须替换成实际棋盘参数：

```bash
.venv/bin/nexarm-fastrua --config configs/nexarm.local.json chessboard \
  --columns 9 --rows 6 --square-mm 20 --output .runs/chessboard-001
```

输出 `corners.jpg` 标明角点编号、0 号原点、红色棋盘 x 轴和绿色 y 轴；`board_pose.json` 仅保存 `T_camera_board`。它表示棋盘到相机的变换，**不是相机到机械臂基座的标定**。固定相机需要实测棋盘到基座关系；腕部相机需要多姿态手眼观测。采集过程不发起机械臂运动。

### 基于实测点的固定相机标定

模型和文件都使用米。D405 光学轴为 x 向图像右方、y 向下、z 向前。基座轴沿原 `nexarm-console` 的正运动学定义，禁止套用论文 FR3 或仿真坐标。

在工作区选择至少六个分散的已知点，获得每点在相机光学坐标系与机械臂基座坐标系中的真实坐标；另测至少三个独立验证点。可用经测量的标定板或已核验的工具尖端触点建立对应。若用机械臂触点，先由现场操作者验证工具点和触点的实际重合。避免仅凭肉眼估计基座坐标。

像素 `(u,v)` 的光学坐标由当前 D405 内参和有效深度得到：`z=depth_m`，`x=(u-ppx)*z/fx`，`y=(v-ppy)*z/fy`。保留采样图像、原始深度、内参、序列号及每个点的测量方式。点集至少覆盖两个独立方向，不能在一条直线上。

本地测量文件格式如下；空数组必须替换为实际数据，不能作为已完成标定使用：

```json
{
  "serial": "实际 D405 序列号",
  "resolution": [640, 480],
  "mount": "fixed",
  "fit": {"camera_m": [], "base_m": []},
  "validation": {"camera_m": [], "base_m": []}
}
```

```bash
.venv/bin/nexarm-fastrua calibrate --points .runs/measured-points.json \
  --output configs/d405-calibration.local.json
```

拟合使用刚体 SVD，不允许缩放或反射。训练点 RMS 与独立验证点最大误差均须不超过 5 mm；超过阈值会拒绝输出。通过此数值检查仍需现场检查坐标轴、桌高及实际点位。

## 4. 工具点和工作区

### Lento 的 TCP 四点标定

打开「相机标定 → TCP 四点标定」。停机并隔离动力后，在可从多个方向接近、周围留空的工作台上牢固安装标定台。用台顶清晰的十字交点作为固定参考点。用治具标明两指的真实夹持中心，标记应与夹持中心重合。保持参考点、治具和爪距不变，四次都对准同一空间位置并核对高度，避免压碰。活动积木、相机画面中心都不能代替实体参考点。

可以点击右侧外部相机画面，在十字交点上添加视觉标记。第一点记录后标记锁定。它仅在当前浏览器标签页中显示，不参与求解或控制。外部相机移动会使画面标记失效，实体参考点移动后需要重开标定。固定点的基座坐标在四点求解后显示。

确保人员离开运动范围、现场可停止设备。采集只读控制器，点动按钮会立即移动关节。标定点动采用 Fast-RUA 的停稳回执，页面显示实测角和目标角。关节停稳后若偏差超出原到位容差，程序暂停采集并保留记录，不追加往返修正。超时、停止或回执异常也会暂停采集。若机械臂持续晃动，请现场急停并排查，切勿反复点动。

1. 已对准时点「已对准，开始自动采集」。需要先用本页点动时选「先调姿」，到位后点「继续自动采集」。
2. 从四个不同方向把夹持中心对准同一个固定点。每次停稳 2.5 秒，保持该页可见。方向相隔至少 10°，同时改变俯仰与滚转，避免只绕一个轴旋转。中间调姿可暂停，误采可撤销。程序可以检查姿态和几何一致性，无法替代现场核对治具是否对准。
3. 网关使用同步关节反馈求解 `p_i + R_i d = c`，其中 `d` 为原生工具坐标系下的局部偏移，`c` 为固定点的基座坐标。用四点残差、姿态分布和偏移量筛除不稳定解。默认四点最大残差不超过 2 mm。
4. 复核使用新采集的 D405 深度和对应标定的独立留出帧。若治具遮挡夹指，在停机并隔离动力后移开治具，再等待自动重采。复核合格才原子更新机器人本机的 `configs/lento-tcp.local.json`。不合格时保留原配置，待标定状态阻止 Lento 启动。取消会话后须重新复核原配置。
5. 移走治具并清空工作区后从 Lento 页面启动新任务。配置仅作用于 Lento 的工具坐标、规划、路径净空和实测回执。原始固件位姿、手眼外参、通用手动控制台和 Fast-RUA 的原始参数保持不变。

采集中间数据保存在 `.runs/lento-tcp/pivot.json`，各次会话保存在 `.runs/calibration/<id>/pivot.json`。网页可下载会话。文件中的偏移单位为毫米，不要再把该值加到基座坐标或相机外参。

### 既有投影记录

运行 `scripts/check_tcp_projection.py --config ... --output ...`，检查红十字是否与两指之间实际夹持中心吻合，并实测其到棋盘平面的高度。本次操作者确认旧投影红点正确，实测 **380 mm**。旧 25 mm 格长下预测 384.469 mm；修正为 24 mm 后预测 **368.115 mm**，尚有约 **11.9 mm** 差异。因此先前高度接近不能作为修正后标定通过的证据，工具点状态回到待核验。

快速物理验收采用一个明确的棋盘点和已知高度垫块：人工缓慢把夹持中心对到该点上方，停稳后记录实际反馈与尺量高度，核对计算偏差。确认后再在取物、放置位置各核对一点；无需重跑软件测试或先训练模型。这个步骤验证物理 TCP、相机外参与基座转换，棋盘图像重投影小不能代替它。

原生模型签名绑定参数文件与实现文件，修改实现后须从保留的真实反馈重新派生位姿和标定文件。采用校准控制器时设置 `calibrated_console_overlay: true`，并把 `console_url` 指向 `18865`；给原控制台的观察配置使用 `8765`，保留签名核验，因此不能在原控制台上直接执行。校准控制器服务不会自动使能机械臂。

在 `configs/nexarm.local.json` 填写：

- `calibration`：相对该配置文件的标定文件路径。
- `tcp_verified`：工具点经现场核验后设为 true。
- `workspace_m`：实测安全操作空间的 `[最小xyz, 最大xyz]`，单位米。
- `table_z_m`：同一基座坐标下的实测桌面高度。
- `minimum_tcp_clearance_m`：根据工具几何设定，不能为完成任务而随意降低。
- `gripper_closed_deg` / `gripper_open_deg`：物理核验后的夹爪端点。

## 5. 由易到难验收

1. `doctor`：配置指定的相机、同步原始深度、模型、SAM3、供电、工具点和标定均通过。第三路 USB 相机未连接时可使用 D405 与外部相机两路配置，报告仍保留第三路的实际状态。
2. `run` 默认模式：让模型识别物体、测量目标并执行 `goto(..., dry_run=True)`，核对打印的基座坐标与现场测量。
3. 人工指定空中安全点，分小步验证方向、跟踪误差和停止功能；不直接从自动抓取开始。
4. 核验适用于当前物体的夹爪朝向及开合量，再做单次抓取、提升与放置。当前接口保持朝向，需要调整朝向时先回到人工技能标定。
5. 固定物体、布局、任务、软件版本和模型，逐次记录成功/失败及失败原因。独立观察物体确实被抓起并放入目标区域后，才可将该次记为成功。

模型结束消息不能自动把 `.runs/.../result.json` 的 `success=null` 改为 true。现场验收应另写带操作者、时间和观察证据的评估记录。
