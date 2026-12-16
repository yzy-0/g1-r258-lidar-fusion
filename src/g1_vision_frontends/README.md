# g1_vision_frontends

Pluggable vision frontend package for the G1 R258 + Livox MID-360 sidecar perception pipeline.

## Nodes

### `r258_yolov7_demo_node`

Consumes onboard R258 (NU4100) YOLOv7 detections together with aligned color and depth frames, estimates per-object distance using a trimmed median over the center 40% × 40% ROI (`0.15 m`–`10.0 m` valid range), and publishes:

- `/perception/semantic_2d` (`g1_perception_msgs/SemanticFrame2D`): deduplicated per detection `header.seq` (`source_frame_id`).
- `/perception/debug_image` (`sensor_msgs/Image`, `rgb8`): optional on-demand overlay (`enable_viz:=true` and at least one subscriber, throttled to ≤ 5 Hz).

#### Subscribed Topics (Private Parameters)

| Parameter | Default | Type |
| --- | --- | --- |
| `~detections_topic` | `/vision_msgs/vision_msgs/Detections` | `vision_msgs/Detection2DArray` |
| `~color_topic` | `/camera/color/image_raw` | `sensor_msgs/Image` (`rgb8`) |
| `~depth_topic` | `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` (`mono16` or `16UC1`, mm) |
| `~sync_tol_ms` | `250.0` | `double` (ms) |
| `~enable_viz` | `true` | `bool` |

## Example Usage

```bash
rosrun g1_vision_frontends r258_yolov7_demo_node _sync_tol_ms:=250.0 _enable_viz:=true
```

## Notes & Known Limitations (Current Stage)

- **Hardware timestamp synchronization**: With `ros_objectdetection_publisher.cpp` patched to use R258 hardware `iFrame->Timestamp` (matching color and depth publishers), measured `dt_det_ms` is median `-25.4 ms` (P95 `41.1 ms`) and `dt_dep_ms` is median `-158.8 ms` (P95 `162.7 ms`) under USB 2.0 3-stream concurrency; default `_sync_tol_ms:=250.0` pairs frames cleanly.
- **USB 2.0 3-stream concurrency**: Under temporary USB 2.0 (`480 Mbps`) operation with 1280×720 color + depth + onboard YOLOv7 enabled simultaneously, measured throughput is ~5–6.8 Hz. Achieving ≥ 10 FPS requires USB 3.0 (`5000 Mbps`, cable `< 1.5 m`) A/B validation.
- **Indoor RGB auto-exposure flicker mitigation**: Under indoor 50 Hz LED lighting, R258 RGB (`Sensor_ID=2`) default `Auto_Sensor_Control=True` may oscillate between alternating bright/dark frames (`~57 ms / 76 ms`). After all streams are subscribed, lock RGB exposure cleanly via:
  ```bash
  rosrun dynamic_reconfigure dynparam set /inudev_ros_nodelet "{'Auto_Sensor_Control': False, 'Sensor_ID': 2, 'Exposure': 6000.0, 'Analog_Gain': 3.0}"
  ```
- **Dependency-free overlay renderer**: `bbox_depth_estimator.cpp` renders 3 px green boxes and 2× scaled 5×7 uppercase ASCII labels (with dark background pills) without OpenCV/FreeType.
- **Physical distance accuracy (T2)**: Depth readout is wired end-to-end (outputs `N/A` inside near blind zone or when valid depth ratio is below threshold), and physical tape-measure ground-truth accuracy (0.5–5 m) is pending field check.
