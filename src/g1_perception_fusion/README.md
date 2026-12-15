# g1_perception_fusion

核心融合感知与独立低优先级可视化包：
- 支路 2B：独立无类别 0.2–2 m 稀疏深度几何补盲基线
- 支路 2A：Mask/ROI 深度前景聚类与 MID-360 逐点补偿关联
- 3D 多目标跟踪（含里程计跳变守卫与语义失效契约）
- 独立可视化进程 `viz_node`（`/perception/debug_image`、`/perception/semantic_cloud`、`/perception/markers`）
