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

## Example Usage (Static Desk Demo)

```bash
rosrun g1_vision_frontends r258_yolov7_demo_node _sync_tol_ms:=600.0 _enable_viz:=true
```

## Known Limitations (Current Stage)

- **USB 2.0 3-stream concurrency**: Under temporary USB 2.0 (`480 Mbps`) operation with 1280×720 color + depth + onboard YOLOv7 enabled simultaneously, measured throughput is ~6–6.5 Hz and cross-topic timestamp offset requires `_sync_tol_ms:=600.0` for static desk demos. Tightening synchronization and achieving ≥ 10 FPS requires USB 3.0 (`5000 Mbps`) A/B validation and SDK `FrameIndex`/acquisition timestamp alignment.
- **Minimal bitmap font**: `bbox_depth_estimator.cpp` uses a lightweight dependency-free 5×7 bitmap glyph subset for debug text rendering (unmapped characters render as blank spaces).
- **Physical distance accuracy (T2)**: Depth readout is wired end-to-end, but physical tape-measure ground-truth accuracy (0.2–5 m) has not yet been calibrated/verified.
