# 现场快照与前置取证报告（2026-12-16，双边复核修订版）

> **报告定位**：本报告为**纯只读现场快照与前置取证记录**（尚非完整 N0、T0、T1 验收通过报告）。所有过度表述已按 `gpt-6.3-astra (high)` 与 Antigravity 双边复核意见收紧。
> **依据方案**：[design-v3.3-r258-lidar-fusion.md](design-v3.3-r258-lidar-fusion.md)

---

## 1. 复核后的结论摘要（区分已观测事实与待补证项）

| 检查项 | 已观测事实（仅限本次快照） | 状态与待补证项 |
|---|---|---|
| **T0｜R258 通道 `8` 彩色观测** | `RGBChannel: 8` 下 `/camera/color/image_raw` 观测到 `1280×720 rgb8`，`max\|R-G\|=196, max\|G-B\|=117`（非三通道相等的灰度图），可作为彩色主线继续推进 | 🟡 **部分通过**（色卡响应、RGB/BGR 顺序、物理镜头来源待补证） |
| **R258 配准深度观测** | `DepthRegistarionChannel: 8` 下 `/camera/aligned_depth_to_color/image_raw` 观测到 `1280×720 mono16`，有效率 `61.2%`，中位值 `2981 mm` | 🟡 **尺寸一致，几何配准待验收**（目标光学系 Z 定义、完整 `K/D/R/P`、边缘重投影与时间配对残差待验证） |
| **USB 2.0 链路与深度 `6.01 Hz`** | 当前枚举在 `1-2.2.4`（`480 Mbps` USB 2.0），彩图 `14.831 Hz`、配准深度 `6.013 Hz` | ⚠️ **首要排查对象（尚未归因）**：需在保持其他参数不变的前提下换插 USB 3.0（`5000 Mbps`）做单变量对照复测 |
| **D435i 占用与红外状态** | 已检查的 `maritime-platform/realsense_publisher.py` 仅通过 `v4l2` 拉取 `/dev/video4` RGB（`yuyv422 1280×720@15`），未显示启动深度流 | 🟡 **投射器状态与串扰待确认**：未实测红外发射状态；若后续保留监控流，须在 N0/N1/N2 中统一该背景负载 |
| **N0｜系统负载与原导航** | 快照时存在 R258 运行与 D435i 监控：`/odom` `9.993 Hz`、`/lio/odom` `9.951 Hz`；`MemAvailable: 5.7 GiB`、`Swap: 5.5/7.5 GiB`、`load: 9.46` | 🟡 **N0 尚未建立**：缺纯原导航基线、Super-LIO/控制 P99 延迟、持续换页率、以及 **`/livox/lidar` 频率与逐点时间实测** |
| **T1｜驱动待整改项** | ① `inudev_ros_nodelet.launch:93` 仍在发 `/map -> /camera_link`；② `InuRosParams.yaml` 的 `DPEConfigDir` 指向跨代 `nu4000c0/`；③ 需核查缓存隔离、流裁切、光学 frame 与冷启动稳定性 | 🔧 待执行限定范围 T1 整改 |

---

## 2. 原始只读快照数据留底

### 2.1 系统资源（含 R258 与 D435i RGB 监控运行态）
- **CPU / 负载**：8 核 ARM，`load average: 9.46, 9.03, 8.87`（含可运行与等待任务，需后续补 CPU 利用率与持续 swap-in/out 统计）
- **内存**：`15Gi total` / `8.9Gi used` / `5.7Gi available`；`Swap: 7.5Gi total, 5.5Gi used`
- **USB 拓扑**：
  - `1-2.2.4`：`2959:4100`（NU4100 / R258）— **`480 Mbps`（USB 2.0）**
  - `2-3`：`8086:0b3a`（RealSense D435i）— **`5000 Mbps`（USB 3.0）**

### 2.2 ROS1 话题、时钟与实时 TF
- **系统时钟比对**：`ros_now - sys_time = -0.000070 s`（仅说明该时刻 ROS 时间与系统壁钟一致，不代表传感器采样时钟已同步）
- **实时 TF 边**：`/map -> /camera_link`（来自 `inudev_ros_nodelet.launch:93`）、`map -> base_link`
- **话题采样**：
  - `/odom`：`9.993 Hz`，`frame_id: map`（`now - stamp ≈ 0.031 s`）
  - `/lio/odom`：`9.951 Hz`，`frame_id: map`（`now - stamp ≈ 0.021 s`）
  - `/livox/lidar`：**本次未测出**（因未 source `livox_ros_driver2` 工作空间，下一轮补测频率、点数、`timebase` 与 `offset_time`）
  - `/camera/color/image_raw`：`14.831 Hz`，`1280×720 rgb8`，`max|R-G|=196, max|G-B|=117`
  - `/camera/aligned_depth_to_color/image_raw`：`6.013 Hz`，`1280×720 mono16`，有效率 `61.2%`
  - `/camera/color/camera_info`：`1280×720`，`fx=576.0, cx=640.0, cy=380.8, D=[0,0,0,0]`（发布畸变系数为零，完整 `K/D/R/P` 待核查）

### 2.3 `InuRosParams.yaml` 文件内容快照（运行值待 `rosparam dump` 交叉核对）
```yaml
FPS: 15
Resolution: 3
DepthChannel: -1
DepthResolution: 1
DepthOutputFormat: 0
DepthPostProcessing: 255
DepthRegistarionChannel: 8
RGBChannel: 8
RGBResolution: 3
RGBOutputFormat: 4
ObjectDetectionType: "SSD"
DPESetting: true
DPEConfigDir: "/opt/Inuitive/InuDev/config/Presets/nu4000c0/"
DPEConfigFile: "DPE_Active_Near_Floor.xml"
```

---

## 3. 双边确认的下一步并行执行计划

1. **实机侧（限定范围 T1 整改 + 受控复测 + 前置补证）**：
   - 保持通道 `8`，先留存 `rosparam dump` 运行值快照；
   - 配合现场换插 USB 3.0（确认 `5000 Mbps`），**保持其他参数不变**单变量复测深度帧率与帧间间隔；
   - 先将 `DPESetting` 设为 `false` 建立基线，再以 `inuservice` 日志确认 `nu4100/DPE_Active_Near_Floor.xml` 加载情况做 A/B 对比；
   - 移除 `inudev_ros_nodelet.launch:93` 默认 `/map -> /camera_link` 与无关 GUI，改用独立 `r258_nodelet_manager`（无实测外参前不发布猜测挂接 TF）；
   - 同步补测 `/livox/lidar` 频率与逐点时间、T0 色卡/RGB-BGR 顺序、D435i 红外状态、以及 R258 安装地面可见视场。
2. **代码侧（离线可编译框架先行，不提前冻结需实测参数）**：
   - 在 `src/g1_perception_msgs/` 落地完整消息草案（含 `source_frame_id`、`session_id`、`distance_3d_m`/`distance_xy_m`、有效期与负载上限）；
   - 在 `src/g1_perception_fusion/` 落地支路 2B 独立几何基线的可编译 C++ 算法骨架与合成数据单测（输入校验、有界队列、无效深度过滤、参数化体素采样、超龄拒绝与故障状态）；真实反投影、地面过滤阈值与 LiDAR 融合联调严格等待上述实测证据闭合后启用。
