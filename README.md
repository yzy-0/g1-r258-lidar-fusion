# g1-r258-lidar-fusion

Unitree G1 可插拔视觉＋激光雷达融合感知测试框架（**芯明 XINMING R258 + Livox MID-360**，ROS1 Noetic / C++17 / Jetson Orin NX）。

## 核心设计原则

- **零侵入只读旁路**：全程只读订阅现有 `Livox MID-360`（`CustomMsg`）与轨迹话题，不修改原导航主干、不发布导航已有 TF、不写入 `/navigation/obstacles_3d`，一键启停。
- **双层可插拔架构**：
  - **独立几何基线（支路 2B）**：0.2–2 m 无类别稀疏深度几何补盲，不依赖任何语义模型。
  - **配置级可替换语义前端（互斥单选）**：
    - `frontend:=r258_yolov7`：R258 芯片（NU4100）端侧 `YOLOV7`（补丁后优先实测，极低 Orin 资源占用）。
    - `frontend:=trt_yolov8_seg`：Orin NX TensorRT 8.5.2 FP16 `YOLOv8n-seg` 像素级实例分割（兜底/进阶）。
    - `frontend:=none`：仅运行几何旁路基线。
- **按需低优先级可视化**：独立进程 `viz_node`（`nice` 降权、`queue_size=1`、无订阅者零渲染），支持 2D 语义+距离叠加图、3D 语义着色点云与 3D 框/距离/速度浮标。

## 目录结构

```text
g1-r258-lidar-fusion/
├── docs/
│   └── design-v3.3-r258-lidar-fusion.md   # 冻结版完整技术方案（v3.3）
└── src/
    ├── g1_perception_msgs/                # 帧级统一消息契约 (SemanticFrame2D / TrackedObject3D)
    ├── g1_vision_frontends/               # 可插拔视觉前端 (R258 端侧 YOLOv7 适配器 / TensorRT YOLOv8n-seg)
    └── g1_perception_fusion/              # 核心融合、3D 跟踪、看门狗降级与独立可视化进程
```

## 文档

- 完整技术设计、SDK 4.36 配置清单、源码补丁与 T0–T5 验收方案见：[docs/design-v3.3-r258-lidar-fusion.md](docs/design-v3.3-r258-lidar-fusion.md)

## R258 独立实时分割查看器

查看器直接使用 InuDev SDK，独占相机，与 R258 ROS 驱动互斥。启动前确认相机空闲，不要停止仍被导航依赖的节点。

在 G1 上从本仓库根目录编译，需要 InuDev SDK、OpenCV 开发包及 C++17 编译器。

```bash
cmake -S src/g1_vision_frontends -B build/r258-viewer \
  -DG1_FRONTENDS_STANDALONE=ON -DG1_BUILD_R258_VIEWER=ON \
  -DINUDEV_ROOT=/opt/Inuitive/InuDev
cmake --build build/r258-viewer --parallel 2
(cd build/r258-viewer && ctest --output-on-failure)
```

在 NoMachine 图形桌面的终端运行，沿用该桌面的 `DISPLAY`，无需启动 ROS。

```bash
export LD_LIBRARY_PATH="/opt/Inuitive/InuDev/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./build/r258-viewer/r258_live_seg_viewer \
  --mode yolact --rgb-channel 8 --output-dir "$HOME/xm/r258-viewer-captures"
```

窗口中按 `1` 看 RGB、`2` 看掩膜、`3` 看叠加图、`s` 保存四种输出。按 `q`、`Esc` 或终端 `Ctrl+C` 退出并释放相机。

OpenCV 4.2.0 的 GTK 后端在 G1 NoMachine 环境中查询 `WND_PROP_VISIBLE` 会返回 `-1`。查看器采用按键或信号退出，避免将该值误判为窗口关闭。请使用上述退出方式，窗口关闭按钮不作为退出依据。

RGB 与 CNN 各由一个线程持续取帧，复制像素后释放 SDK 帧；每路队列最多保留 8 帧，避免渲染或配对等待拖慢取帧。收到首对时间戳差不超过默认 50 ms 的 RGB/掩膜时打印日志，之后每 5 秒报告进度，退出时打印配对总数。`dropped` 合计时间戳匹配拒绝与队列满时主动丢弃的帧。

2026-12-17 在 G1、InuDev 4.39.0012.44、OpenCV 4.2.0 GTK 环境实测，修复版持续显示超过 60 秒，累计显示 488 对同步帧，定期日志中的时间差约 19–20 ms，保存图像与 `q` 退出均通过；现有深度估计单元测试 1/1 通过。此结果仅覆盖短时功能验证，未完成 30 分钟稳定性验收。

此窗口仅用于观察分割输出，类别来自 SDK 标签，像素对齐质量与识别准确率需要另行验收。`seg` 模式曾出现请求类型 1、返回类型 6 的异常，保留输出类型检查，不能据此宣称 ICNet 已通过。
