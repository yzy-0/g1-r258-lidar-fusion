# Unitree G1 视觉＋激光雷达融合感知完整技术方案（芯明 R258 主测冻结版）

> **文档状态**：工程执行冻结终版（**v3.2 — APPROVED DESIGN FREEZE**，已完成 Antigravity × GPT 多轮辩论、源码实证与双边签字，架构级阻塞项 0，2026-12-15）
> **联合制定与审查**：Antigravity（实机核查、源码实证与架构监督）× GPT / Codex（多轮辩论与逐章严审）
> **关联会话**：`codex://threads/01a2786f-881f-7f03-85da-2a993a2f903a`
> **目标平台**：Unitree G1 导览机器人（`<G1_SSH_HOST>`，Jetson Orin NX 16GB / Ubuntu 20.04 / ROS1 Noetic）

---

## 1. 项目目标与总体定位

### 1.1 核心目标
在保持 Unitree G1 现有 **Livox MID-360 + Super-LIO + `service_planner_node` + `g1_locomotion_node`** 稳定定位与导航主干不变的前提下，以 **芯明 XINMING R258 双目立体深度相机** 为第一期唯一主测视觉传感器，构建一套独立的 **C++ 轻量级视觉＋激光雷达融合感知系统**，重点验证并量化 R258 在以下 4 个维度的实际工程价值：
1. **近场与低矮障碍物补盲**（0.2–2 m 桌椅腿、纸箱、窄门框、悬空物及未知低矮物等雷达稀疏/漏检区域）；
2. **语义识别与动态行人跟踪**（识别行人、桌椅等目标，并在连续局部轨迹系下估计运动速度与方向）；
3. **100 mm 大基线中距离深度（0.2–5 m）与全局快门抗转身拖影能力**；
4. **InuDev SDK 4.36 与 ROS1 驱动在 Orin NX 剩余 4.9 GiB 共享内存约束下的工程稳定性**。

### 1.2 总体技术路线拍板（已冻结）
- **零侵入只读旁路定位**：本次为**独立测试接入**，**严禁修改或影响现有雷达导航主干**（`livox_lidar_publisher2`、`Super-LIO`、`service_planner_node`、`g1_locomotion_node` 及其 TF/话题均保持只读，不写入 `/navigation/obstacles_3d`）。
- **双层可插拔框架**：
  1. **系统级可插拔**：视觉驱动（独立 `r258_nodelet_manager`）＋融合节点＋独立可视化进程封装为独立 ROS1 工程包，一键启停；停止或拔掉相机时，原纯雷达导航 100% 零感知、零影响。
  2. **几何基线与语义前端解耦**：将 **支路 2B（无类别稀疏深度几何补盲）** 确立为不依赖任何语义模型的**独立几何旁路基线**；语义前端（前端 A / 前端 B）作为**配置级可替换、互斥启用**的语义增强层（launch 参数单选，严禁双前端同开）——**前端 A（R258 端侧 `YOLOV7`）打完 15 行原厂源码补丁后优先实测，若三路并发不达标则配置级无缝切前端 B（Orin TensorRT `YOLOv8n-seg`）**，后端融合与可视化零改动。
- **主测视觉**：芯明 **R258**（模组 `M4.51L` / 芯片 `NU4100A0`）。即使 T0 最终确认其通道 4 仅输出灰度图，也按 **灰度双分支策略** 继续主测 R258，不切换主测对象。
- **机载原配相机处理**：G1 头部原生 **Intel RealSense D435i** 在主测 R258 期间保持**完全停流与关闭红外投射器**（防止 USB `Bus 002` 争抢及红外散斑串扰），仅保留用于后续可选的红外串扰对照（IR-0/1/2）与横向评测。
- **主几何与定位**：保留 **Livox MID-360 + Super-LIO**，第一期**不引入 FAST-LIVO2**（不重构主定位）、**不引入学习式 BEV**（算力/数据成本过高）。
- **融合与可视化**：借鉴 **LV-DOT**（目标级多传感器关联＋3D 多目标跟踪）与 **PointPainting**（点云投影语义赋值），并增加**不依赖 YOLO 类别的稀疏深度几何补盲支路**；提供按需订阅的 **2D 语义+距离叠加图** 与 **RViz 3D 语义着色点云 + 3D 框/距离/速度浮标**。

---

## 2. G1 实机硬件平台、传感器型号与 SDK 全景（实测基线）

### 2.1 计算平台与基础软件栈（实机核实）

| 项目 | 实测规格 / 版本 | 工程约束 |
|---|---|---|
| 计算主机 | NVIDIA Jetson Orin NX（8 核 ARM `aarch64`） | — |
| 物理内存 | 16 GB（`free -h` 实显 `15Gi`） | 导航＋R258 驱动稳定运行时已用约 `9.7Gi`，**剩余可用约 `4.9Gi`**（CPU/GPU 统一共享内存） |
| 系统 / JetPack | Ubuntu 20.04.6 LTS / L4T `R35.3.1`（JetPack 5.1.1） | 第一期冻结系统版本，不升级 JetPack |
| AI / 视觉栈 | CUDA `11.4.298`、TensorRT `8.5.2`（`libnvinfer8`）、OpenCV `4.2.0` | 生产推理采用 C++ + TensorRT 8.5.2 FP16（静态 shape，离线建 engine），禁止生产常驻 PyTorch |
| ROS 版本 | ROS1 Noetic（`/opt/ros/noetic`） | 关键路径 C++ 实现，推理队列深度 = 1（最新帧优先） |

### 2.2 全传感器硬件与 SDK 对照总表（实机核实）

| 传感器角色 | 硬件型号 / 芯片 / 标识 | 接口与实测状态 | SDK / 驱动与版本 | 现有/目标 ROS1 话题与消息类型 |
|---|---|---|---|---|
| **主测视觉相机** | **芯明 XINMING R258**<br>模组：`M4.51L`<br>芯片：Inuitive `NU4100A0`<br>SN：`409201G262600025` | USB 3.0 Type-C（`2959:4100`）<br>实测：`Bus 002 Device 009`（`2-2.2.4`），**`5000 Mbps`**<br>供电：5V/1.5A（≤4.5W），线长 ≤1.5 m | **InuDev SDK `4.36.0016.06`**（armv8/gcc-7.3，`/opt/Inuitive/InuDev`）<br>服务：`inuservice`（systemd active）<br>ROS1 驱动：`inudev_ros_nodelet`（`~/xm/ros/ros1-main`，已打 4.36 `CHoleFillFilterParams` 补丁） | `/camera/color/image_raw`（`Image`, `rgb8`）<br>`/camera/color/camera_info`（`CameraInfo`）<br>`/camera/aligned_depth_to_color/image_raw`（`Image`, `mono16`, 单位 mm）<br>（关闭 `/depth/depth2pc` 全量点云） |
| **主几何激光雷达** | **Livox MID-360**（内置 IMU） | 以太网直连 | `livox_ros_driver2`（节点 `/livox_lidar_publisher2`） | `/livox/lidar`（`livox_ros_driver2/CustomMsg`，含逐点 `timebase + offset_time`）<br>`/livox/imu`（`sensor_msgs/Imu`） |
| **机载原配相机（本期停流）** | **Intel RealSense D435i**<br>基线 50 mm，深度全局/RGB 卷帘 | USB 3.0（`8086:0b3a`）<br>实测：`Bus 002 Device 003`（`2-3`），**`5000 Mbps`** | `librealsense2 2.50.0` + `ros-noetic-realsense2-camera`（已预装） | **主测 R258 期间保持停流**，确认无进程占用且红外投射器关闭 |
| **现有定位与导航** | Super-LIO + 规划控制栈 | ROS1 内部话题 | `/relocation_node`、`/service_planner_node`、`/g1_locomotion_node` | `/odom`（`nav_msgs/Odometry`, `frame_id: "map"`, `child_frame_id: "base_link"`）<br>`/lio/odom`（`nav_msgs/Odometry`, `frame_id: "map"`）<br>`/navigation/obstacles_3d`（`sensor_msgs/PointCloud2`） |

---

## 3. 芯明 R258 硬件、SDK 4.36 与驱动深度解析

### 3.1 R258 硬件与标定档位规格

| 参数项 | 规格 / 本机实测值 |
|---|---|
| 深度原理 / 基线 / 量程 | 双目主动红外立体视觉（IR 双目＋散斑投射），基线 **100 mm**，标称量程 **0.2–5 m** |
| 理论测距优势 | 按 $\sigma_Z \approx \frac{Z^2 \cdot \sigma_d}{f \cdot B}$，100 mm 基线相对 50 mm 基线在同焦距同视差精度下随机误差理论减半（须以 T2 实测为准） |
| 快门与 IMU | 规格书标称深度/RGB 均为全局快门（T3 实测确认通道 4 实际快门）；内置 6 轴 IMU（本期禁用） |
| 标定缓存目录 | `/opt/Inuitive/InuDev/config/InuSensors/409201G262600025/temperature_low/{Full,Binning,VerticalBinning}/NU4K/SystemParameters.yml` |
| 标定档位（IR / RGB） | **Full**：IR `1080×720`（fc 540/510）、RGB `1280×720`（fc 576, cc 640.03/380.83）<br>**Binning**：IR `544×360`（fc 272/255）、RGB `640×480`（fc 381.46, cc 326.39/254.33）<br>**VerticalBinning**：IR `1080×360`、RGB `1280×360` |
| `InuModelDB.csv` 模组定义 | `M4.51L,NU4100A0`：RGB 通道明确为 **`4:RGB`**；内置 DPE 预设为 `DPE_Active_Common.xml`；具备 `Sout_cnn_0` / `cnn_sensor_0` 端侧 AI 通道（对应 `cnn_4100`，留作后期评估） |

### 3.2 InuDev SDK 4.36 分层架构与驱动选型

```text
R258 硬件 (NU4100A0 + 双目 IR + 散斑投射 + 通道 4 成像 + IMU)
        │  USB 3.0 (5000 Mbps，Linux 内核 USB 驱动，无需 InuDriver)
        ▼
InuService (/opt/Inuitive/InuDev/bin/InuService, systemd 后台流控与固件通信)
        │  本地 IPC (127.0.0.1)
        ▼
InuDev SDK 4.36 (/opt/Inuitive/InuDev/{lib,include,pythonsdk})
  ├── CInuSensor::Init() / Start() / GetCalibrationData(CCalibrationData&, channelID, temp)
  ├── CImageStream (通道 4 图像流，支持 eRaw / eBGR / eBGRA / eRGBA)
  ├── CDepthStream (深度流，支持 EPostProcessing::eRegistration 注册到通道 4)
  └── pythonsdk (离线诊断/抓帧工具)
        │
        ▼
ROS1 驱动 inudev_ros_nodelet (~/xm/ros/ros1-main，独立 nodelet_manager)
        │  /camera/color/image_raw + /camera/aligned_depth_to_color/image_raw + camera_info
        ▼
独立 C++ 融合感知节点 g1_perception_fusion
```

- **T0–T5 第一期**：完成 4 项整改后复用 `inudev_ros_nodelet`；灰度定性诊断使用 **Windows `InuView` / Linux 原生 InuDev C++ 示例** 直接绕过 ROS 层排查。
- **后期产品化升级（可选）**：若 `inudev_ros_nodelet` 长期压测拷贝开销过大或不稳定，再替换为 **InuDev C++ SDK + 轻量 ROS1 发布节点**。

### 3.3 已实测暴露的 5 个关键坑点与闭环要求

| # | 实测坑点 | 源码 / 实机证据 | 闭环要求 |
|---|---|---|---|
| 1 | **USB3 下通道 4 仍输出灰度图** | `5000 Mbps` 下 `/camera/color/image_raw`（1280×720, `rgb8`）实测 `max\|R-G\|=max\|G-B\|=0`；`InuRosParams.yaml` 注释注明通道 4 芯片原生为 YUV，历史 Raw=1 报 `101 (eY, 10-bit Y)` | 执行第 4 节 T0 排查 + A/B 双分支策略 |
| 2 | **深度未真正配准到通道 4** | `ros_depth_publisher.cpp:747` 参数名官方拼写为 **`DepthRegistarionChannel`**（少 `t`），当前 `-1`，未启用 SDK `eRegistration`，输出仅为 544×360 未对齐深度 | 设为 `DepthRegistarionChannel: 4`，确保配准深度与目标通道 4 同尺寸同内参并做重投影验收 |
| 3 | **默认 launch 污染导航 `/map` TF** | `inudev_ros_nodelet.launch` 发布 `/map -> /camera_link` 静态 TF，话题 `frame_id` 硬编码 `camera_link`；`output:=screen` 时会拉起无 DISPLAY 即崩溃的 `rqt_console` | 移除默认 `/map` TF 与 `rqt_console`，改用独立光学坐标系且绝不重复发布导航 TF |
| 4 | **`~/.ros/camera_info` 触发 SIGSEGV** | 放入 YAML 缓存后 `nodelet_manager` 启动即 **SIGSEGV（exit -11）** | 隔离该目录 YAML，依赖 `GetCalibrationData()` 动态内参 + 独立 `nodelet_manager`，验收 10/10 冷启动 |
| 5 | **DPE 预设路径跨代混用风险** | `InuRosParams.yaml` 开启了 `DPESetting: true` 且指向 **`Presets/nu4000c0/DPE_Active_Near_Floor.xml`**，但 R258 模组 `M4.51L` 是 **`NU4100A0`** | **未经兼容性确认不得加载跨代 XML**；先设 `DPESetting: false`，并**必须通过 `journalctl -u inuservice` 日志实证实际加载的 DPE XML** |

---

## 4. R258 灰度问题排查 SOP 与 A/B 双分支策略

### 4.1 T0 最小成本定性 SOP（先定性，不盲目刷固件）

| 步骤 | 执行动作 | 判定结论 |
|---|---|---|
| Step 1 | 镜头前放置高饱和红/绿/蓝色卡，依次物理遮挡 RGB 镜头与左右 IR 镜头，观察通道 4 画面变化 | 确认通道 4 对应物理 RGB 镜头，排除取错 IR 传感器 |
| Step 2 | 停止 ROS 节点，用 Windows `InuView` 或 Linux 原生 InuDev C++ SDK 示例直接拉取通道 4 | **原生彩色、ROS 灰度** → 修 `ros_webcam_publisher.cpp` 格式转换；**原生也灰度** → 进入 Step 3 |
| Step 3 | 打印原生 SDK `CImageFrame` 的 `Format`、`BytesPerPixel`、`Width/Height` 与原始字节（若为 YUV 查 U/V 分量是否恒为 `128`） | 区分是 Host 解码/显示转灰，还是芯片/ISP 输出无色度 |
| Step 4 | 若原生通道 4 芯片输出确认无色度，持 `M4.51L` + SN `409201G262600025` + `InuService` 日志联系芯明技术支持 | 最终定性是固件/ISP 开关还是硬件单色模组 |

### 4.2 A/B 双分支并行推进策略

- **分支 A（恢复真彩色）**：直接走标准 RGB-D + LiDAR 融合链路（通道 4 真彩 → YOLOv5s FP16 → 结合配准深度与 MID-360 输出 3D 语义目标）。
- **分支 B（确认为灰度 `R=G=B`）**：**不切换 D435i，继续主测 R258**：
  - **零训练成本基线**：直接复用驱动输出的 3 通道相同灰度图 `[Gray, Gray, Gray]`（不重复扩展内存）送入原版 **YOLOv5s FP16**；
  - **能力与边界明确**：人体、桌椅、纸箱、门框等结构/轮廓目标完整可测；100 mm 双目深度、全局快门动态成像与雷达几何融合**不受灰度影响**；明确不做颜色分类、不承诺原 RGB 数据集 mAP；
  - **按需微调**：仅在 G1 实机视角 R258 灰度测试集上核心类别召回率 < 85% 时，才做灰度增强＋实机数据微调（保持 3 通道输入，不改网络第一层为单通道）。

---

## 5. R258 ROS1 驱动四项必改整改与冻结配置

### 5.1 推荐起测参数（`InuRosParams.yaml`）与格式/带宽契约

```yaml
IP_Address: "127.0.0.1"
Device_ID: ""
FPS: 15                          # 15 FPS 起测，稳定后再压测 30 FPS

# 低带宽匹配起测档位（以 SDK 4.36 实测枚举组合为准）
Resolution: 1                    # 1 = Binning
DepthChannel: -1
DepthResolution: 1               # 1 = Binning (544x360)
DepthOutputFormat: 0             # 0 = Depth (mm, mono16)
DepthPostProcessing: 255         # SDK 默认推荐后处理
DepthRegistarionChannel: 4       # 【必改】保留官方拼写 Registarion，配准到通道 4 (RGB)
DepthConfidence: 0
DepthScale: 1                    # 1 = 1 mm

RGBChannel: 4                    # M4.51L 的通道 4
RGBResolution: 1                 # 起测优先 1 (640x480)；高清需求时再压测 3 (1280x720)
RGBOutputFormat: 4               # 4 = eBGR（驱动内部转为 ROS rgb8 发布；T0 确认格式转换契约）
RGBPostProcessing: 0
RGBRegistrationChannel: -1

PointCloudFormat: 0
PointCloudRegistrationChannel: 4
DPESetting: false                # 【必改】禁止未经验证加载 nu4000c0 跨代 XML；T1 日志确认实际加载的 DPE 配置
```

- **格式转换与配准契约**：
  - 核实 `ros_webcam_publisher.cpp` 在 `RGBOutputFormat: 4 (eBGR)` 下的 **BGR → RGB** 通道转换（避免红蓝反转影响分支 A 彩色检测），保证发布话题 `/camera/color/image_raw` 编码严格为 `rgb8`。
  - 开启 `DepthRegistarionChannel: 4` 后，**配准深度 `/camera/aligned_depth_to_color/image_raw` 必须与目标通道 4 图像保持同尺寸、同内参，且 `frame_id` 统一为 `g1_r258_rgb_optical_frame`**；若 SDK 4.36 实测未自动同尺寸，则由融合节点使用标定内外参重投影，**严禁简单 resize**。
- **未压缩应用层带宽精确估算（`640×480 @ 15 FPS`）**：
  - 通道 4 图像（`rgb8`, 3 B/px）：$640 \times 480 \times 3 \times 15 = \mathbf{13.82\text{ MB/s}}$
  - 配准深度（`mono16`, 2 B/px）：$640 \times 480 \times 2 \times 15 = \mathbf{9.22\text{ MB/s}}$
  - **两路合计：约 `23.04 MB/s`**（不含 USB 协议开销与 ROS 拷贝）。
- **配置生效核对（T1 必做）**：节点启动后必须依次核对 **YAML 文件 → ROS 参数服务器（`rosparam dump`）→ `dynamic_reconfigure` → `inuservice` 日志中的 SDK 实际生效值**，并保存配置快照归档。

### 5.2 四项必改整改项

1. **深度配准整改**：按 5.1 节设置 `DepthRegistarionChannel: 4` 与 `DPESetting: false`，日志核实实际 DPE 文件，实测配准尺寸、内参与边缘重投影一致性。
2. **TF 树隔离整改**：
   - 从 `inudev_ros_nodelet.launch` 移除 `/map -> /camera_link` 静态发布及 `rqt_console`。
   - **重要声明**：下方目标 TF 树仅为**拟接入的相机挂接关系设计，不得视为实机已有链路**；R258 节点**严禁重复发布 `map`/`odom`/`base_link` 等导航已有 TF**，每条 TF 边仅允许唯一发布者：
   ```text
   [现有机器人导航 TF 树（保持唯一发布者，禁止相机节点触碰）]
   └── <实际安装刚体 Frame（T4 前由 URDF/实机确认）>
         ├── livox_frame (MID-360，现有)
         └── g1_r258_link (新增静态或动态外参挂接)
               ├── g1_r258_rgb_optical_frame   ← 通道 4 图像 & 配准深度共用 frame_id
               └── g1_r258_depth_optical_frame ← 仅用于原始未配准深度诊断
   ```
3. **高开销流裁切**：仅启用通道 4 图像、配准深度与 `CameraInfo`；关闭 `/depth/depth2pc` 全量点云（640×480@30 XYZRGB 吞吐 ~147 MB/s）、左右原始 IR、fisheye、全分辨率 RViz 点云与长时全量 rosbag。
4. **崩溃隔离**：保持 `~/.ros/camera_info/` 无 R258 YAML 缓存，依赖 SDK `GetCalibrationData()`；使用独立 `r258_nodelet_manager` 与融合节点进程隔离，验收连续 10/10 冷启动零 SIGSEGV。

---

## 6. 安装外参、时空同步与联合标定闭环

### 6.1 安装位置外参方案（头部刚性 vs 躯干跨关节）

| 安装位置 | 外参模型 | 标定与补偿要求 | 推荐度 |
|---|---|---|---|
| **方案 A：头部刚性安装**（与 MID-360 同固联 G1 无颈部关节头部壳体） | **静态 6-DoF 外参** $T_{\text{r258} \leftarrow \text{mid360}}$ | 大尺寸标定板直接联合标定；配合 `CustomMsg` 逐点去畸变与位姿 SLERP 补偿至曝光时刻；检查支架防抖及不遮挡 MID-360 视场 | **一期首选** |
| **方案 B：躯干安装**（与头部 MID-360 间跨腰部活动关节） | **动态运动学外参** $T(t) = T_{\text{base} \leftarrow \text{r258}}(t)^{-1} \cdot T_{\text{base} \leftarrow \text{mid360}}(t)$ | 分别标定至各自刚体＋依赖 URDF 与带时间戳腰部关节状态插值；关节反馈未同步对齐前仅允许腰部固定静态测试 | 二期扩展 |

### 6.2 D435i 红外散斑串扰隔离（主测 R258 前置条件）
- 主测 R258 期间，确认无任何进程或 ROS 节点占用 D435i、红外投射器完全熄灭。
- 后续如需评估双机并存，单开三组对照实验：**IR-0**（仅 R258）、**IR-1**（R258 + D435i 关投射器）、**IR-2**（R258 + D435i 开投射器），统计深度有效率、空洞率与平面噪声。

### 6.3 时间同步闭环（动态融合阻塞项）
1. **时钟域与来源核查（T4 前置必查）**：实测确认以下 4 类时间戳的单位、时钟域（系统壁钟 `CLOCK_REALTIME` / 单调钟 / 设备硬件钟）与来源：
   - R258 通道 4 图像曝光时间戳 `t_rgb` 与配准深度时间戳 `t_depth`；
   - Livox `CustomMsg` 的 `timebase + offset_time`（逐点采样时刻 `t_pt`）；
   - 连续轨迹里程计时间戳 `t_odom`。
2. **统一时间轴与偏移/漂移估计**：将上述时间戳映射至统一 ROS 时间轴，离线采集静止＋转身数据估计固定时延偏移（offset）与长期时钟漂移（drift），并在融合节点中做在线补偿。
3. **配对残差与严格插值规则**：
   - 分别统计 **RGB–Depth 帧间配对残差** 与 **跨传感器（R258–MID-360）同步残差**，目标均为 **P95 ≤ 10 ms**；
   - 单帧跨传感器同步残差 **> 20 ms** 时，**直接跳过本次视觉关联**（不得硬配）；
   - 维护 1–2 s 位姿环形缓存，使用平移线性插值＋四元数 SLERP 补偿点云至 `t_rgb`；**严禁在缺乏前后包围位姿样本时进行时间外推**（缺包围样本则跳过该帧）。
4. **联合标定与动态重投影数值验收**：
   - 静态重投影误差（独立验证集）：中位数 **≤ 3 px**（640×480 目标优先压至 ≤ 2 px）；
   - 动态重投影误差（30°/60°/90°/s 原地转身）：**P95 ≤ 6 px**，且无随角速度线性增长的系统性横向漂移。

### 6.4 连续轨迹源确认与里程计跳变保护（动态跟踪阻塞项）
- 实测 `/odom` 与 `/lio/odom` 的 `frame_id` 均为 `"map"`。**T4 之前必须通过“触发重定位＋原地转身”实机实验**，确认是否存在连续无重定位跳变的局部轨迹源（如 Super-LIO 局部里程计话题或去跳变增量位姿）；**若无连续轨迹源，不得验收动态目标速度跟踪**。
- 融合节点必须内置 **轨迹连续性守卫**：一旦检测到时间戳回退、相邻帧位姿突跳（如位置跳变 > 0.15 m 或航向跳变 > 10°）或轨迹重置，**立即清空位姿环形缓存与所有跟踪器状态、暂停速度输出**，待连续 3 帧轨迹恢复平滑后再重新初始化跟踪。

---

## 7. 可插拔软件框架、融合感知架构与语义/距离可视化设计

### 7.1 推荐工程框架与包结构（ROS1 Noetic / C++17 / 三包解耦）

为满足 **“零侵入原雷达系统 + 几何基线独立运行 + 语义前端配置级可替换”**，采用标准 **ROS1 Catkin + C++17 + 帧级统一话题契约** 三包框架（不引入 `pluginlib` 等过度抽象），独立建包，不修改原有导航工程任何一行代码：

```text
g1_vision_fusion_ws/src/
├── g1_perception_msgs/                 # 帧级统一语义/融合消息包（解耦前端与后端）
│   └── msg/
│       ├── SemanticObject2D.msg        # class_id, label, score, RegionOfInterest bbox, mask_encoding (NONE/RAW8), mask_data (仅 bbox 局部)
│       ├── SemanticFrame2D.msg         # Header(采集曝光时间戳), image_width, image_height, source_id, SemanticObject2D[] objects
│       ├── TrackedObject3D.msg         # id, label, pose, size, velocity, distance, source, is_valid
│       └── TrackedObject3DArray.msg
├── g1_vision_frontends/                # 【可插拔前端层】launch 互斥单选，输出同一 /perception/semantic_2d
│   ├── r258_onboard_adapter_node       # 前端 A（补丁后优先实测）：适配 R258 端侧 YOLOV7 (/vision_msgs/Detections) + 统一类别映射
│   └── trt_yolov8_seg_node             # 前端 B（兜底/进阶）：Orin NX TensorRT 8.5.2 FP16 YOLOv8n-seg（像素级局部 Mask）
└── g1_perception_fusion/               # 【核心融合 + 独立可视化进程】不关心前端型号，语义缺席时支路 2B 照常工作
    ├── src/
    │   ├── time_sync_buffer.cpp        # CustomMsg 逐点时间补偿 + 位姿 SLERP（含跳变守卫，严禁外推）
    │   ├── sparse_geom_supplement.cpp  # 【独立几何基线 2B】无类别 0.2–2m 稀疏深度几何补盲（不依赖任何语义前端）
    │   ├── roi_depth_cluster.cpp       # 【语义增强支路 2A】Mask/BBox 内 R258 配准深度前景聚类
    │   ├── lidar_vision_associator.cpp # 几何优先关联 + 语义失效守卫 + 点云语义着色
    │   ├── tracker_3d.cpp              # 连续轨迹系下 3D Kalman + Hungarian 多目标跟踪
    │   └── viz_node.cpp                # 【独立低优先级进程】nice 降权、queue_size=1、无订阅者零渲染
    └── launch/
        └── g1_r258_fusion_test.launch  # 一键启停：frontend:=none | r258_yolov7 | trt_yolov8_seg, enable_viz:=false|true
```

**帧级消息与传输硬契约**：
- **严禁传全图 Mask**：`mask_data` 仅存储 `bbox` 局部区域（`mask_encoding` 首版仅实现 `NONE / RAW8`），避免 1280×720 多实例全图 Mask 产生 >130 MB/s 序列化风暴。
- **统一类别表与单前端互斥**：前端 A/B 必须映射到同一套室内导览 `class_id` 与 `label`；launch 强制互斥，严禁双前端同时发布 `/perception/semantic_2d`。

### 7.2 端到端数据流（双支路融合 + 按需可视化）

```text
                   ┌── 前端 A (默认，零 Orin 算力)：R258 端侧 NU4100 YOLOV7 (/vision_msgs/Detections)
R258 通道 4 ───────┤
(640x480@15, rgb8) └── 前端 B (可选，像素级 Mask)：Orin TensorRT FP16 YOLOv8n-seg (640x640, Batch=1)
                                                 │ 统一接口：/perception/semantic_2d
                                                 ▼
R258 配准深度 (mono16) ─┬──→ [2A. Mask/ROI 深度前景聚类] ───→ 语义 3D 候选 ──────────┐
                        └──→ [2B. 无类别稀疏深度几何补盲] ──→ 未知低矮/近场几何候选 ──┤
                              (0.2–2m 体素降采样 + 地面滤除，不依赖 YOLO 类别)         │
                                                                                       ▼
MID-360 (CustomMsg) ────────→ [3. 逐点去畸变与外参投影] ──────────────→ [4. 几何优先融合与关联]
连续轨迹源 (跳变守卫) ──────┘  (只读订阅，仅包围插值)                                   │
                                                                                       ▼
                                                                       [5. 3D 多目标跟踪 (KF + Hungarian)]
                                                                                       │
                     ┌─────────────────────────────────────────────────────────────────┼────────────────────────────┐
                     ▼                                                                 ▼                            ▼
      /perception/tracked_objects                                     /perception/obstacles_3d            【按需可视化支路】
      (3D框/类别/距离/速度/来源)                                       (PointCloud2, 仅旁路对照)          ├── /perception/debug_image
                                                                                                         ├── /perception/semantic_cloud
                                                                                                         └── /perception/markers
```

### 7.3 R258 端侧 YOLO 源码补丁清单与双前端切换条件

经源码核查 `ros_objectdetection_publisher.cpp`（第 51–145 行），原生驱动共享 `CRosSensor` 会话（不重复打开设备）且空帧会发空数组，但存在 **4 处原厂代码缺陷**，因此前端 A 必须先打极简补丁再参与 T3 并发实测：

- **前端 A（R258 端侧 `YOLOV7`）4 项必打源码补丁（~15 行）**：
  1. 增加 `if (iError != InuDev::eOK) return;` 判错保护，错误帧严禁发布伪空帧；
  2. 每帧回调更新外层 `mObjects.header.stamp`（原厂仅在构造函数赋过一次值！），时间戳必须追溯至 `iFrame->Timestamp` 对应的源图像采集时刻；
  3. 保留 `iFrame->FrameIndex` 用于帧号核对，并把 `it->Confidence` 写入 `results[0].score`（原厂丢弃了置信度，并把 `ClassID` 塞进了 `frame_id`）；
  4. T3 实测核定 `ClosedRectTopLeft/Size` 坐标系（归一化 vs 像素），由 `r258_onboard_adapter_node` 统一换算到目标参考图像像素坐标。
- **自动切前端 B 条件**：若 T3 实机三路并发（通道 4 + 配准深度 + 端侧 `YOLOV7`）出现掉帧 > 20%、延迟超标或时间戳无法与配准深度对齐，则直接配置级切至 **前端 B（Orin TensorRT 8.5.2 FP16 `YOLOv8n-seg`，静态 `640×640` letterbox, Batch=1）**，后端融合与可视化零改动。

### 7.4 语义失效契约（严禁过期/错误语义参与融合）

| 场景 | 规定行为 |
|---|---|
| 正常推理，检测到目标 | 发布有效 `SemanticFrame2D` |
| 正常推理，未检测到目标 | 发布 `objects=[]`（有效空帧），立即清除历史语义结果 |
| `iError != eOK` 或帧无效 | **不发布伪空帧**，记录限频告警与错误计数 |
| 语义帧超龄或时间匹配失败 | 该次融合禁用语义，**严禁无限复用上一帧历史语义** |
| 语义前端退出或切换 | 立即清空旧语义缓存，**支路 2B 几何补盲继续独立运行** |

### 7.5 独立可视化进程与资源隔离设计

`viz_node` 作为独立低优先级进程运行（`nice` 降权、`queue_size=1`），**无订阅者时零渲染且解除重型输入订阅**，防止拖慢原有 MID-360 + Super-LIO 导航：

| 可视化话题 | 消息类型与限频 | 查看工具 | 呈现内容 |
|---|---|---|---|
| `/perception/debug_image` | `sensor_msgs/Image`（`rgb8`, **≤ 5 Hz**，缩放后绘制） | `rqt_image_view` / RViz Image | R258 原图叠加 **语义分割 Mask（前端 B）或检测框（前端 A）+ 类别名 + 融合距离（如 `person 2.35m`）+ 速度** |
| `/perception/semantic_cloud` | `sensor_msgs/PointCloud2`（`XYZRGB`, **≤ 2 Hz**，先降采样再着色） | RViz（Color Transformer: `RGB8`） | MID-360 降采样点云＋R258 近场补盲点按语义类别着色，直观看到 **3D 语义分割点云**（严禁复制整帧雷达点云展示） |
| `/perception/markers` | `visualization_msgs/MarkerArray`（≤ 5 Hz） | RViz MarkerArray | 每个融合目标的 **3D 包围盒 + 顶部悬浮文字（类别 / 精确距离 m / 速度 m/s / 观测来源）+ 运动速度箭头** |

### 7.6 融合决策规则与只读导航边界

| 观测组合 | 融合策略 |
|---|---|
| **语义 3D 候选（R258 深度）+ MID-360 一致** | 输出高置信度融合 3D 语义目标（几何位置以雷达/加权为准，类别来自视觉，近场轮廓由 R258 补齐） |
| **语义 2D 框 + MID-360 有效（R258 深度失效）** | 保留雷达 3D 几何位置，满足 2D 投影关联时附加视觉类别 |
| **无类别稀疏深度补盲（支路 2B）有效 + MID-360 稀疏/盲区** | 经连续 ≥ 2–3 帧时序确认后，输出未知类别近场几何障碍（`source=vision_geom`），**解决未知低矮物/细杆/纸箱漏检** |
| **仅 MID-360（视觉未检出）** | **强制保留未知类别几何障碍**（严禁因视觉未识别而删除雷达障碍物） |
| **仅 R258 2D 检出（无深度无点云）** | 仅记录 2D 语义，绝不虚构 3D 距离 |
| **R258 深度与 MID-360 明显冲突** | 保留冲突标记并降权，不直接做简单平均 |

- **测试期严格只读边界**：本次测试**全程停留于 P0 旁路阶段**——只读订阅 `/livox/lidar` 与连续轨迹源，**绝对不修改、不覆盖 `/navigation/obstacles_3d`**；仅当 T0–T5 全部量化通过且你明确授权下一阶段后，才评估 P2 受控接入规划器。

---

## 8. Orin NX 资源红线与降级状态机

### 8.1 统一资源红线（以“导航＋R258 驱动稳定运行”为统计基线）

| 资源 / 性能维度 | 硬约束与验收指标 |
|---|---|
| **新增内存预算** | 新增融合＋推理模块峰值占用 **≤ 2.5 GiB** |
| **整机内存水位线** | `MemAvailable < 2.0 GiB` → **预警**（关可视化、降检测帧率）；`MemAvailable < 1.5 GiB` → **强制降级**（停推理并释放缓冲）；零 OOM、零持续 swap |
| **新增 CPU 占用** | 相机驱动与配准 ≤ 1.0 核 + 推理前后处理 ≤ 0.5 核 + 融合跟踪 ≤ 1.0 核，合计 **≤ 2.5 核**（总计 8 核） |
| **GPU 与延迟** | 整机 GPU 持续利用率 < 70%；TensorRT FP16 单帧推理 **P95 ≤ 30 ms**；采集到融合端到端 **P95 ≤ 150 ms**（目标 ≤ 100 ms） |
| **推理部署约束** | TensorRT Engine **离线构建**、限制 Workspace、预分配并复用显存/内存；禁用生产期 PyTorch |
| **原链路保护** | Super-LIO 与运动控制 P95 耗时退化 **≤ 10%**，零新增超时违约 |

### 8.2 独立看门狗与故障降级状态机

- **触发条件（任一满足即触发）**：R258 图像/深度超龄（> 200 ms）、断流、TF 查询失败、里程计跳变未恢复、TensorRT 推理超时、融合进程退出、或 `MemAvailable < 1.5 GiB`。
- **失效与回退动作（严禁沿用陈旧视觉障碍）**：
  - **P0 旁路阶段**：融合节点发布健康状态 `DEGRADED/FAULT` 并停止发布融合障碍（**旁路静音**），记录告警日志。
  - **P2 仲裁接入阶段**：独立看门狗或规划器消费端超时机制在 **≤ 200 ms** 内将视觉支路置为失效（**仲裁回退**），100% 切换回原有纯 MID-360 障碍流，待视觉恢复稳定（连续 10 帧健康）后再平滑重新接入。

---

## 9. 分阶段实操 SOP 与量化验收总表（T0–T5）

### 9.1 T0–T5 执行 SOP 明细（含启动入口、采集对象与失败退出条件）

| 阶段 | 启动命令 / 工具入口 | 关键配置文件 / 采集话题 | 统计验证入口 | 失败退出 / 阻断条件 |
|---|---|---|---|---|
| **T0｜灰度定性**（P0） | 停 ROS 节点：`pkill -f inudev_ros_nodelet`<br>Windows `InuView.exe` 或 Linux `/opt/Inuitive/InuDev/bin` 原生示例 / `pythonsdk` 抓通道 4 | 实物红绿蓝色卡＋遮挡测试；记录 `CImageFrame` 格式与 `journalctl -u inuservice` | 统计原始帧 `max\|R-G\|`、`max\|G-B\|` 或 YUV 的 U/V 均值/方差 | 无法确认图像物理来源则暂停进入 T1；若确认为灰度则锁定分支 B 继续推进 |
| **T1｜驱动整改与稳定性**（P0） | 确认 D435i 停流（`ps aux \| grep realsense`）<br>按增量顺序启流：原生单流 → 深度 → 深度＋通道 4 → 配准深度 → `roslaunch inudev_ros_nodelet.launch output:=log` | `InuRosParams.yaml`（`DepthRegistarionChannel: 4`, `DPESetting: false`）；`rosparam dump` 配置快照；`journalctl -u inuservice` 查实际 DPE XML | 10 次冷启动脚本 + `rostopic hz` + `free -h` 30 min 监控 | 冷启动出现任一次 SIGSEGV、30 min 丢帧 > 1%、`MemAvailable < 1.5 GiB`、或发现重复发布导航 TF，立即回退排查 |
| **T2｜100 mm 深度与配准**（P0） | 运行 T1 整改后的 R258 节点；独立激光测距仪/卷尺标定真值距离 | `/camera/color/image_raw`、`/camera/aligned_depth_to_color/image_raw`、`/camera/color/camera_info`（0.2–5 m 分段，每距离 ≥ 300 帧） | 离线 Python 统计脚本：分别统计原始深度与配准深度的中位误差、P95、时间标准差、有效率与中心配准误差 | 配准深度与通道 4 边缘错位 > 3 px（中位），或 0.5–3 m 核心区间有效率严重异常，需修正配准后再进 T3 |
| **T3｜端侧 YOLO 与全局快门动态**（P1） | 安装 `inudev_cnn_4100` 至 `/opt/Inuitive/`，启用 R258 端侧 `YOLOV7`（`/vision_msgs/Detections`）验证前端 A；按需用 `trtexec` 构建 `YOLOv8n-seg` FP16 验证前端 B；G1 以 0/30/60/90°/s 原地转身 | 采集 `/camera/color/image_raw`、`/vision_msgs/Detections` 与 `/perception/debug_image`（对比自动曝光 vs 固定短曝光） | 统计检测帧率、端侧/GPU 耗时 P95、静态/动态召回率、连续漏检帧数与垂直线形变 | 前端 A 帧率 < 10 FPS 或端侧不可用时，无缝切换前端 B（`YOLOv8n-seg` FP16，目标 ≥ 15 FPS / P95 ≤ 30 ms）；核心静态召回 < 85%（分支 B）记录后评估微调 |
| **T4｜联合标定、同步与融合**（P1） | 先执行重定位＋转身实验确认连续轨迹源；再跑标定板采集与 `g1_perception_fusion` C++ 节点 | `/livox/lidar`（`CustomMsg`）、连续轨迹话题、R258 通道 4 ＋配准深度＋`camera_info` | 统计时间戳残差分布（RGB–Depth 与跨传感器）、静/动态重投影误差、里程计跳变保护触发日志 | **阻塞门槛**：无连续轨迹源、跨传感器残差 P95 > 10 ms、静态重投影中位 > 3 px 或动态 P95 > 6 px，不得进入 T5 |
| **T5｜量化对照、导航零影响与故障注入**（P1） | ① 感知三组对照：同批数据离线回放 **A 纯 MID-360** vs **B 纯 R258** vs **C 融合**；<br>② **导航零影响三组实机对照**：**N0 纯原导航基线** vs **N1 融合(关可视化)** vs **N2 融合(全可视化被订阅)**；<br>③ 60 min 压测＋故障注入（拔相机/杀推理/限内存） | 覆盖平地、墙面、桌椅腿、纸箱、低矮物、行人横穿、转身、弱光（每场景 ≥ 10 次）；记录 MID-360 丢帧、Super-LIO 频率与 P99 延迟、导航控制周期抖动 | 按统一真值口径输出感知对照报表 + 导航退化对照报表 + 故障降级响应时间 | 任一故障注入未在 200 ms 内失效回退、N1/N2 导致 Super-LIO/导航 P99 退化 > 10%、60 min 内 OOM/崩溃、或核心指标未达 9.2 门槛 |

### 9.2 量化验收门槛总表（T5 最终签字标准）

| 评价维度 | 验收门槛（建议工程基线，以实机数据校准） | 统计口径说明 |
|---|---|---|
| **0.2–2 m 近场障碍召回率** | 融合组 C 较纯雷达组 A 提升 **≥ 10 个百分点**（或 A 已 ≥ 95% 时不下降） | 独立几何真值，共同视场与全视场分别统计 |
| **小型/低矮障碍漏检率** | 融合组 C 较纯雷达组 A 相对降低 **≥ 20%** | 含无类别稀疏深度补盲支路（2B）贡献 |
| **障碍物误报率** | 融合组 C 较纯雷达组 A 增幅 **≤ 2 个百分点** | 相同评价区域与时间窗 |
| **目标测距精度** | $\text{MAE}_C \le 1.10 \times \text{MAE}_A$（分距离段统计） | 独立测距真值，不把 MID-360 当绝对真值 |
| **核心类别语义识别** | 人体等核心冻结类别召回率 **≥ 85%** | 单独评价语义能力（纯雷达记为 N/A） |
| **动态目标连续性** | 融合组 C 较纯 R258 组 B 连续漏检事件减少 **≥ 20%** | 须在已验证的连续局部轨迹源下测试 |
| **实时性与稳定性** | 融合 **≥ 10 Hz**、端到端 **P95 ≤ 150 ms**、单帧推理 **P95 ≤ 30 ms**；连续运行 **60 min** 零崩溃/零 OOM，`MemAvailable ≥ 1.5 GiB` | 实机在线压测 |
| **故障降级与恢复** | 拔相机、杀推理、断 TF、内存告警 4 类故障注入 **100% 在 ≤ 200 ms 内降级**，原纯雷达导航无感继续，恢复后可自动重连 | 区分 P0 旁路静音与 P2 仲裁回退 |

> **扩展项（P2/P3，待 T0–T5 验收后按需立项）**：分支 B 灰度数据微调、跨腰部动态外参、IR-0/1/2 双机红外串扰与 D435i 横向评测、NU4100 `cnn_4100` 端侧推理卸载。
