# Unitree G1 视觉＋激光雷达融合感知完整技术方案（芯明 R258 主测冻结版）

> **文档状态**：工程执行修订版（**v3.3**，已合入 `gpt-6.3-astra (high)` 深度复核 R1–R10 全部补修项；实机达标以 N0/T0–T5 证据为准，2026-12-16）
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
- **接口隔离与性能回归边界（R1）**：本次为**独立测试接入**，保证**导航接口绝对隔离**（不修改原有 `livox_lidar_publisher2`、`Super-LIO`、`service_planner_node`、`g1_locomotion_node` 代码，不覆盖 `/navigation/obstacles_3d`，不重复发布导航已有 TF）。鉴于旁路进程共享 CPU/GPU/内存带宽与散热，物理上不承诺“100% 零影响”，而以 **N0/N1/N2 性能回归门槛**（P99 延迟、超时次数、丢帧率）和进程组资源限制（内存压力下优先约束/回收旁路进程）为验收硬标准。
- **双层可插拔框架**：
  1. **系统级可插拔**：视觉驱动（独立 `r258_nodelet_manager`）＋融合节点＋独立可视化进程封装为独立 ROS1 工程包，一键启停；停止或拔掉相机时，原纯雷达导航接口完全独立。
  2. **几何基线与语义前端解耦**：将 **支路 2B（无类别稀疏深度几何补盲）** 确立为不依赖任何语义模型的**独立几何旁路基线**；语义前端（前端 A / 前端 B）作为**受控重启、配置级可替换、互斥启用**的语义增强层（launch 参数单选，切前端须连带停掉端侧 CNN 本体，严禁双前端同开）——**前端 A（R258 端侧 `YOLOV7`）补丁并验证源帧对应后优先实测，不达标则配置级切前端 B（Orin TensorRT `YOLOv8n-seg`）**，后端融合与可视化零改动。
- **主测视觉**：芯明 **R258**（模组 `M4.51L` / 芯片 `NU4100A0`）。基于 2026-12-16 实机快照，当前工作主线为 **`RGBChannel: 8` + `DepthRegistarionChannel: 8`**（已观测到 `1280×720 rgb8` 非灰度彩色与同尺寸深度）；历史通道 4 灰度排查保留为故障回退分支。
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
| **主测视觉相机** | **芯明 XINMING R258**<br>模组：`M4.51L`<br>芯片：Inuitive `NU4100A0`<br>SN：`409201G262600025` | USB 3.0 Type-C（`2959:4100`）<br>历史（12-15）：`2-2.2.4` `5000 Mbps`；**当前快照（12-16）**：`1-2.2.4` **`480 Mbps`（USB 2.0，需换回 USB3）**<br>供电：5V/1.5A（≤4.5W），线长 ≤1.5 m | **InuDev SDK `4.36.0016.06`**（armv8/gcc-7.3，`/opt/Inuitive/InuDev`）<br>服务：`inuservice`（systemd active）<br>ROS1 驱动：`inudev_ros_nodelet`（`~/xm/ros/ros1-main`，已打 4.36 `CHoleFillFilterParams` 补丁） | `/camera/color/image_raw`（`Image`, `rgb8`, 通道 `8`）<br>`/camera/color/camera_info`（`CameraInfo`）<br>`/camera/aligned_depth_to_color/image_raw`（`Image`, `mono16`, 配准目标通道 `8`）<br>（禁用 `/depth/depth2pc` 全量点云） |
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
| `InuModelDB.csv` 模组定义 | `M4.51L,NU4100A0`：文件中原始记载为 `4:RGB,8,4`（实机当前运行 `RGBChannel: 8` 出非灰度彩色，文件字段与运行通道编号的对应关系留待核对）；内置 DPE 预设为 `DPE_Active_Common.xml`；具备 `Sout_cnn_0` / `cnn_sensor_0` 端侧 AI 通道（对应 `inudev_cnn_4100`，用于前端 A 优先实测，详见 §7.3） |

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

- **分支 A（恢复真彩色）**：直接走标准 RGB-D + LiDAR 融合链路（通道 4 真彩 → 前端 A 端侧 `YOLOV7` 或前端 B Orin `YOLOv8n-seg` → 结合配准深度与 MID-360 输出 3D 语义目标）。
- **分支 B（确认为灰度 `R=G=B`）**：**不切换 D435i，继续主测 R258**：
  - **零训练成本基线**：直接复用驱动输出的 3 通道相同灰度图 `[Gray, Gray, Gray]`（不重复扩展内存）送入当前所选前端（前端 A 端侧 `YOLOV7` 或前端 B `YOLOv8n-seg` FP16）；
  - **能力与边界明确**：100 mm 双目深度、全局快门动态成像与支路 2B 几何融合**不受灰度影响**；人体/桌椅/箱体等结构轮廓目标具可测性但低对比度/小目标召回可能下降，明确不做颜色分类、不承诺原 RGB 数据集 mAP；
  - **按需微调**：仅在 G1 实机视角 R258 灰度测试集上核心类别召回率不达标时，再对前端 B（`YOLOv8n-seg`）做灰度增强＋实机数据微调（保持 3 通道输入，不改网络第一层为单通道）。

---

## 5. R258 ROS1 驱动四项必改整改与冻结配置

### 5.1 推荐起测参数（`InuRosParams.yaml`）与格式/带宽契约

```yaml
IP_Address: "127.0.0.1"
Device_ID: ""
FPS: 15                          # 15 FPS 起测，稳定后再压测 30 FPS

# 当前实测工作档位（1280x720，通道 8；原 640x480 Binning 保留为低带宽候选档位）
Resolution: 3                    # 3 = Full
DepthChannel: -1
DepthResolution: 1               # 1 = Binning
DepthOutputFormat: 0             # 0 = Depth (mm, mono16)
DepthPostProcessing: 255         # SDK 默认推荐后处理
DepthRegistarionChannel: 8       # 【当前工作通道】保留官方拼写 Registarion，配准到通道 8 (RGB)
DepthConfidence: 0
DepthScale: 1                    # 1 = 1 mm

RGBChannel: 8                    # 当前实测非灰度彩色通道（与 InuModelDB.csv 第 18 列 8 对应）
RGBResolution: 3                 # 3 = Full (1280x720)；低带宽候选为 1 (640x480)
RGBOutputFormat: 4               # 4 = eBGR（驱动内部转为 ROS rgb8 发布；T0 补证 RGB/BGR 顺序）
RGBPostProcessing: 0
RGBRegistrationChannel: -1

PointCloudFormat: 0
PointCloudRegistrationChannel: 8 # 与 RGB 通道保持一致；全量点云通过无订阅不启流 + 禁止默认订阅禁用
DPESetting: false                # 【T1 先建基线】先设 false 日志核实默认加载项，再与 nu4100/DPE_Active_Near_Floor.xml 做 A/B 对比
```

- **格式转换、配准 Z 定义与备用重投影契约（R3）**：
  - 核实 `ros_webcam_publisher.cpp` 在 `RGBOutputFormat: 4 (eBGR)` 下的 **BGR → RGB** 通道转换，保证 `/camera/color/image_raw` 编码严格为 `rgb8`。
  - 开启 `DepthRegistarionChannel: 4` 后，必须实机确认并冻结：① 配准深度值究竟是**目标 RGB 光学系轴向深度 Z** 还是原深度相机 Z；② 对应图像是畸变图还是校正图（决定使用哪套 `K/D/R/P`）；③ 无效值/饱和值/空洞填充规则；④ 同尺寸、同内参且 `frame_id` 统一为 `g1_r258_rgb_optical_frame`。
  - **备用重投影路径（消除 §5.1/§5.2 冲突）**：若 SDK 配准经 T2 验证不达标，则显式将驱动切回**原始未配准深度流**（`DepthRegistarionChannel: -1`），由融合节点读取原始深度＋真实标定内外参执行带 Z-buffer 遮挡处理的重投影；**严禁对已配准深度重复配准，严禁简单 resize**。
- **SDK/C++ 生命周期与 ABI 窄范围审计（R7）**：T1/T3 编码前核查回调缓冲区所有权（回调返回后是否被复用）、停流/断连与回调的并发析构顺序、gcc-7.3 SDK 动态库与 C++17 应用的 `libstdc++`/OpenCV ABI 兼容性；仅隔离 R258 专属缓存文件，不清空影响其他相机的共享 `~/.ros/camera_info` 目录。
- **未压缩应用层有效载荷带宽（十进制 MB，不含 USB 协议与 ROS 序列化，不可直接等同 USB 线上流量）**：
  - **当前 `1280×720 @ 15 FPS` 档**：RGB8 `41.472 MB/s` + 配准深度 `27.648 MB/s` = **`69.120 MB/s`（约 `552.96 Mbps`）**（按 12-16 实测 `14.831 / 6.013 Hz` 合计约 `52.10 MB/s`）；
  - **低带宽候选 `640×480 @ 15 FPS` 档**：RGB8 `13.824 MB/s` + 配准深度 `9.216 MB/s` = **`23.040 MB/s`**。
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

### 6.3 时间同步闭环与完整杆臂运动补偿（R4，关键取证前移至 T1）
1. **时钟域与来源核查（前移至 T1 必查）**：实测确认 R258 图像/深度、Livox `CustomMsg`（`timebase + offset_time`）与轨迹里程计的采样时间、接收时间与处理完成时间，区分真实采样时刻与主机回调到达时刻。
2. **统一时间轴与完整杆臂补偿公式**：
   - 对于刚性安装，静态场景点的运动补偿必须包含实际里程计跟踪刚体 $B$ 与雷达 $L$ 之间的杆臂变换 $T_{B\leftarrow L}$（不可省略，否则转身会产生系统投影误差）：
     $$p_{C(t_c)} = T_{C\leftarrow L}\, T_{L\leftarrow B}\, T_{W\leftarrow B}(t_c)^{-1}\, T_{W\leftarrow B}(t_p)\, T_{B\leftarrow L}\, p_{L(t_p)}$$
   - 自运动补偿无法消除行人自身运动，动态目标需限制雷达观测时间窗并结合跟踪速度补偿/放宽关联门限。
3. **配对残差与严格插值规则**：
   - 分别定义并统计 **RGB–Depth 配对差**（增加单帧超差丢弃门槛 > 15 ms）、**点云观测时间窗** 与 **跨传感器同步残差**（P95 ≤ 10 ms，单帧 > 20 ms 跳过视觉关联）；
   - 维护 1–2 s 位姿环形缓存，使用平移线性插值＋四元数 SLERP 补偿至 `t_rgb`；**严禁在缺乏前后包围位姿样本时进行时间外推**。
4. **联合标定与动态重投影数值验收**：
   - 静态重投影误差（独立验证集）：中位数 **≤ 3 px**（640×480 目标优先压至 ≤ 2 px）；
   - 动态重投影误差（30°/60°/90°/s 原地转身）：**P95 ≤ 6 px**，且无随角速度线性增长的系统性横向漂移。

### 6.4 连续轨迹源确认、近场视场实测与跳变保护（R4/R6，前移至 T1）
- **近场可见视场实测（R6）**：相机标称 0.2 m 最小测距不等于能看到机器人脚前 0.2 m 地面；水平地面最近可见距离近似为 $d_{\min} \approx \frac{h}{\tan(\theta + \phi_v/2)}$（$h$ 为光心高度、$\theta$ 为俯角、$\phi_v$ 为垂直视场角），且受机身遮挡限制。**T1 必须先实测地面实际可见范围**，再据此确定支路 2B 的地面过滤（随机身俯仰/横滚自适应重力方向）、体素尺度（保留细杆/桌腿）、2A/2B 去重与纯雷达障碍候选生成规则。
- **连续轨迹源与跳变守卫**：实测 `/odom` 与 `/lio/odom` 均在 `"map"` 系下，**T1 前置核查并在 T4 前通过重定位＋转身实验确认连续局部轨迹源**；无连续轨迹源不得验收动态速度跟踪。融合节点内置跳变守卫：检测到时间回退、位姿突跳（> 0.15 m 或 > 10°）或轨迹重置时，立即清空位姿缓存与跟踪器状态、暂停速度输出，待连续 3 帧恢复平滑后重新初始化。

---

## 7. 可插拔软件框架、融合感知架构与语义/距离可视化设计

### 7.1 推荐工程框架与包结构（ROS1 Noetic / C++17 / 三包解耦）

为满足 **“零侵入原雷达系统 + 几何基线独立运行 + 语义前端配置级可替换”**，采用标准 **ROS1 Catkin + C++17 + 帧级统一话题契约** 三包框架（不引入 `pluginlib` 等过度抽象），独立建包，不修改原有导航工程任何一行代码：

```text
g1_vision_fusion_ws/src/
├── g1_perception_msgs/                 # 帧级统一语义/融合消息包（解耦前端与后端）
│   └── msg/
│       ├── SemanticObject2D.msg        # class_id, label, score, RegionOfInterest bbox, mask_encoding (NONE/RAW8), mask_data (仅 bbox 局部)
│       ├── SemanticFrame2D.msg         # Header(采集曝光时间戳), source_frame_id, session_id, image_width, image_height, optical_frame_id, source_id, SemanticObject2D[] objects
│       ├── TrackedObject3D.msg         # Header, id, label, pose, size, velocity, distance_3d_m, distance_xy_m, obs_age_ms, valid_until, source, is_valid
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

**帧级消息、负载上限与契约硬约束（R5）**：
- **源帧身份与会话世代**：`SemanticFrame2D` 必须携带采集时间戳、`source_frame_id`、`session_id`（防重启/重连旧帧混淆）、参考图像宽高与光学坐标系。
- **局部 Mask 负载上限**：`mask_data` 仅存储 `bbox` 局部行主序紧密排列数据（`NONE / RAW8`），并设置硬上限（如单帧最多 16 个实例、总 Mask 载荷 ≤ 1.5 MB/帧，防止 20 个接近全图 Mask 飙至 92 MB/s）；超限时按置信度截断。
- **`TrackedObject3D` 口径**：明确输出坐标系、观测年龄、有效期限，以及 `distance` 为相对 `base_link` 原点到目标最近表面的水平/三维距离。
- **统一类别表与单前端互斥**：前端 A/B 映射统一类别表版本；launch 强制受控重启互斥单选，切离前端 A 时必须同步停掉端侧 CNN 本体而非仅停 adapter。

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
- **自动切前端 B 条件**：若 T3 实机三路并发（通道 8 + 配准深度 + 端侧 `YOLOV7`）出现掉帧 > 20%、推理延迟超标，或**端侧检测结果与通道 8 源帧无法建立稳定对应关系**，则配置级受控重启切至 **前端 B（Orin TensorRT 8.5.2 FP16 `YOLOv8n-seg`，静态 `640×640` letterbox, Batch=1）**，并同步停掉端侧 CNN 本体。注：若问题出在 RGB–Depth 或跨传感器时钟同步本身，切换前端 B 无法修复，须独立解决传感器同步。

### 7.4 语义失效契约（严禁过期/错误语义参与融合）

| 场景 | 规定行为 |
|---|---|
| 正常推理，检测到目标 | 发布有效 `SemanticFrame2D` |
| 正常推理，未检测到目标 | 发布 `objects=[]`（有效空帧），**仅清除本帧语义观测，严禁据此立即删除仍有几何支持的轨迹（R5）** |
| `iError != eOK` 或帧无效 | **不发布伪空帧**，记录限频告警与错误计数 |
| 语义帧超龄或时间匹配失败 | 该次融合禁用语义，**严禁无限复用上一帧历史语义** |
| 语义前端退出或切换 | 立即清空旧语义缓存，**支路 2B 几何补盲继续独立运行** |

### 7.5 独立可视化进程与资源隔离设计（R9）

`viz_node` 作为独立低优先级进程运行（`nice` 降权、`queue_size=1`），**降采样在跨进程传输前完成**，**无订阅者时零渲染且解除重型输入订阅**；目标消失或故障时必须发送 Marker 删除/过期动作；机载运行 RViz 的开销必须计入 T5 的 N2 对照。

> **着色诚实度声明（R9）**：前端 A（2D 检测框）投影仅提供 **“框约束语义着色”**，不可冒充像素级语义分割；前端 B（`YOLOv8n-seg`）也必须结合深度遮挡过滤，防止把前景框后的背景点误染成目标。

| 可视化话题 | 消息类型与限频 | 查看工具 | 呈现内容 |
|---|---|---|---|
| `/perception/debug_image` | `sensor_msgs/Image`（`rgb8`, **≤ 5 Hz**，缩放后绘制） | `rqt_image_view` / RViz Image | R258 原图叠加 **语义分割 Mask（前端 B）或检测框（前端 A）+ 类别名 + 融合距离（如 `person 2.35m`）+ 速度** |
| `/perception/semantic_cloud` | `sensor_msgs/PointCloud2`（`XYZRGB`, **≤ 2 Hz**，先降采样再着色） | RViz（Color Transformer: `RGB8`） | MID-360 降采样点云＋R258 近场补盲点按语义类别着色（前端 A 为**框约束语义着色**，前端 B 为结合深度遮挡的**实例 Mask 语义着色**，严禁复制整帧雷达点云展示） |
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

### 8.1 统一资源红线与全状态峰值预算（R8）

以“导航＋R258 驱动稳定运行”为新增基线（覆盖常驻、启动初始化、满目标数、可视化开启、异常重启 5 种状态；包含 `inuservice` 增量、驱动、前端、融合、可视化与录包）：

| 资源 / 性能维度 | 硬约束与验收指标 |
|---|---|
| **新增内存预算与硬上限** | 新增模块峰值 **≤ 2.5 GiB**；对实例数、Mask 总字节、点云点数、线程数与缓存长度设硬上限 |
| **整机内存水位线（带滞回）** | `MemAvailable < 2.0 GiB` → **预警**（关可视化、降检测帧率）；`< 1.5 GiB` → **强制降级**（通过直接退出推理子进程可靠归还 CUDA context 内存）；恢复至 `≥ 2.2 GiB` 持续 10 s 才允许恢复，防震荡 |
| **进程组资源隔离（R1）** | 旁路感知与可视化运行在独立进程组/cgroup 内存软硬限内，确保全局内存承压时**优先限制/回收旁路进程而非导航进程** |
| **新增 CPU 占用** | 相机驱动与配准 ≤ 1.0 核 + 推理前后处理 ≤ 0.5 核 + 融合跟踪 ≤ 1.0 核，合计 **≤ 2.5 核**（总计 8 核） |
| **GPU 与延迟** | 整机 GPU 持续利用率 < 70%；TensorRT FP16 单帧推理 **P95 ≤ 30 ms**；采集到融合端到端 **P95 ≤ 150 ms**（目标 ≤ 100 ms）；**禁止在导航验收期间运行 `trtexec` 构建 Engine** |
| **原链路回归门槛（R1）** | N1/N2 相对 N0：Super-LIO 与运动控制 **P99 延迟退化 ≤ 10%**，零新增超时违约，MID-360 零新增丢帧 |

### 8.2 独立看门狗与无矛盾故障降级状态机（R10）

- **独立健康监控**：看门狗必须独立于融合与推理进程（融合进程崩溃退出时无法由自身发 `DEGRADED/FAULT`，须由独立看门狗/消费端消息过期机制接管，并清理残留 Marker 与缓存）。
- **与运行帧率绑定的故障检测窗口（R10）**：
  - 在目标 **USB3 15 Hz**（帧周期 ~67 ms）工作态下，故障检测窗口设为 **> 150 ms**（≥ 2.2 帧），降级执行时间 **≤ 50 ms**（含轮询/调度余量，总降级耗时目标 ≤ 200 ms）；
  - 若处于低频运行态（例如当前 USB2 下深度 6.01 Hz，帧周期 ~166 ms），**不得硬套 150 ms 阈值**，须按 `max(150 ms, 2.5 × 目标帧周期)` 配置并在 USB3 复测达标后再锁定 150 ms 窗口。
  - **动作区分**：P0 旁路阶段由看门狗标记 `FAULT` 并清空残留可视化；P2 仲裁阶段立即切回纯 MID-360 障碍流，严禁沿用陈旧视觉障碍，待连续 10 帧健康后平滑恢复。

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

> **扩展项（P2/P3，待 N0 + T0–T5 验收后按需立项）**：分支 B 前端 B 灰度数据微调、跨腰部动态外参、IR-0/1/2 双机红外串扰与 D435i 横向评测、以及 P2 规划器受控仲裁接入。
