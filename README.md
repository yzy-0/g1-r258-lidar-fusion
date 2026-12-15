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
│   └── design-v3.2-r258-lidar-fusion.md   # 冻结版完整技术方案（v3.2）
└── src/
    ├── g1_perception_msgs/                # 帧级统一消息契约 (SemanticFrame2D / TrackedObject3D)
    ├── g1_vision_frontends/               # 可插拔视觉前端 (R258 端侧 YOLOv7 适配器 / TensorRT YOLOv8n-seg)
    └── g1_perception_fusion/              # 核心融合、3D 跟踪、看门狗降级与独立可视化进程
```

## 文档

- 完整技术设计、SDK 4.36 配置清单、源码补丁与 T0–T5 验收方案见：[docs/design-v3.2-r258-lidar-fusion.md](docs/design-v3.2-r258-lidar-fusion.md)
