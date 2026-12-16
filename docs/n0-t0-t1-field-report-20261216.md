# N0 基线 + T0 灰度定性 + T1 前置取证报告（2026-12-16）

> **执行方式**：全过程纯只读探查，未修改或重启 G1 上任何正在运行的导航或相机进程。
> **依据方案**：[design-v3.3-r258-lidar-fusion.md](design-v3.3-r258-lidar-fusion.md)

---

## 1. 重大结论摘要

| 检查项 | 实测结论 | 状态 |
|---|---|---|
| **T0｜R258 彩色/灰度定性** | **破案并锁定分支 A（真彩色）**：`M4.51L` 真彩 ISP 通道为 **`8`**（非 `4`）。当前 `RGBChannel: 8` 下 `/camera/color/image_raw` 实测 `1280×720 rgb8`，`max\|R-G\|=196, max\|G-B\|=117` | ✅ 通过 |
| **R258 深度配准尺寸与有效率** | `DepthRegistarionChannel: 8` 下 `/camera/aligned_depth_to_color/image_raw` 实测 **`1280×720 mono16`**（与 RGB 同尺寸），有效像素率 `61.2%`，中位深度 `2981 mm` | ✅ 同尺寸对齐 |
| **USB 带宽状态** | **发现降级**：R258 当前枚举在 `1-2.2.4`（**USB 2.0 `480 Mbps`**），导致配准深度帧率被压至 **`6.01 Hz`**（彩图 `14.83 Hz`） | ⚠️ 需现场换回 USB 3.0（5000 Mbps） |
| **D435i 红外串扰核查** | `maritime-platform/realsense_publisher.py` 仅通过 `v4l2` 读取 D435i 的 RGB 流（`yuyv422 1280×720@15`），**未开启深度流及红外散斑投射器** | ✅ 无红外串扰，无需停监控流 |
| **N0｜原导航基线与负载** | `/odom` `9.99 Hz`、`/lio/odom` `9.95 Hz`；`MemAvailable: 5.7 GiB`，**`Swap 已用 5.5 GiB / 7.5 GiB`**，`load average: 9.46`（8 核） | ⚠️ 负载与 Swap 偏高，验证优先测端侧 YOLOv7 路线 |
| **T1｜驱动待整改 2 项** | ① `inudev_ros_nodelet.launch:93` 仍在发布 `/map -> /camera_link` 静态 TF；② `InuRosParams.yaml` 的 `DPEConfigDir` 仍指向跨代 `nu4000c0/`（而 `/opt/Inuitive/InuDev/config/Presets/nu4100/` 存在原生预设） | 🔧 待授权执行 T1 整改 |

---

## 2. 原始实测数据留底

### 2.1 系统与资源（N0 快照）
- **CPU / 负载**：8 核 ARM，`load average: 9.46, 9.03, 8.87`
- **内存**：`15Gi total` / `8.9Gi used` / `5.7Gi available`；`Swap: 7.5Gi total, 5.5Gi used`
- **USB 拓扑**：
  - `1-2.2.4`：`2959:4100`（NU4100 / R258）— **`480 Mbps`（USB 2.0）**
  - `2-3`：`8086:0b3a`（RealSense D435i）— **`5000 Mbps`（USB 3.0）**

### 2.2 ROS1 话题、时钟与实时 TF
- **时钟对齐**：`ros_now - sys_time = -0.000070 s`（系统壁钟同步）
- **实时 TF 边**：
  - `/map -> /camera_link`（来自 `inudev_ros_nodelet.launch:93` 的 `link_broadcaster`，T1 需移除）
  - `map -> base_link`（来自现有定位链路）
- **话题频率与状态**：
  - `/odom`：`9.993 Hz`，`frame_id: map`（`now - stamp ≈ 0.031 s`）
  - `/lio/odom`：`9.951 Hz`，`frame_id: map`（`now - stamp ≈ 0.021 s`）
  - `/camera/color/image_raw`：`14.831 Hz`，`1280×720 rgb8`，`max|R-G|=196, max|G-B|=117`
  - `/camera/aligned_depth_to_color/image_raw`：`6.013 Hz`，`1280×720 mono16`，有效率 `61.2%`
  - `/camera/color/camera_info`：`1280×720`，`fx=576.0, cx=640.0, cy=380.8, D=[0,0,0,0]`（已校正无畸变）

### 2.3 当前 `InuRosParams.yaml` 生效关键项快照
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
DPEConfigDir: "/opt/Inuitive/InuDev/config/Presets/nu4000c0/"   # 需改为 nu4100/
DPEConfigFile: "DPE_Active_Near_Floor.xml"
```

---

## 3. 下一步行动建议（T1 整改 → 三包代码落地）

1. **现场硬件动作**：将 R258 换插至 USB 3.0 直连口，确认 `speed=5000Mbps` 后复测配准深度帧率（预期从 `6.01 Hz` 恢复至 `~15 Hz`）。
2. **T1 最小整改（仅改 R258 专属配置）**：
   - 将 `DPEConfigDir` 从 `nu4000c0/` 改为 `nu4100/`，核对 `inuservice` 日志确认加载 `nu4100/DPE_Active_Near_Floor.xml`（并与 `DPESetting: false` 做短时对比）；
   - 注释 `inudev_ros_nodelet.launch:93` 的 `/map -> /camera_link` 静态 TF，并给 R258 分配独立 `nodelet_manager` 名（如 `r258_nodelet_manager`）。
3. **基于实测契约开工写三包代码**：由于 `1280×720` 真彩 + 同尺寸配准深度 + 无畸变内参已完全实证，T1 整改复核后即可在仓库 `src/` 下正式实现 `g1_perception_msgs` 与支路 2B 独立几何基线。
