# g1_vision_frontends

可插拔视觉语义前端包（launch 互斥单选，统一输出 `/perception/semantic_2d`）：
- `r258_onboard_adapter_node`：适配 R258 端侧 `YOLOV7`（`/vision_msgs/Detections`）
- `trt_yolov8_seg_node`：Orin NX TensorRT 8.5.2 FP16 `YOLOv8n-seg` 像素级实例分割
