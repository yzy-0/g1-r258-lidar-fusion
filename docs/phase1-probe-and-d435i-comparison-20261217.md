# Phase 1 Field Report: R258 Onboard 5-Mode Probe & R258 vs D435i Baseline Comparison (2026-12-17)

## 1. Environment & Zero-Intrusion Verification
- **Platform**: Unitree G1 (Jetson Orin NX 16 GB, Ubuntu 20.04, ROS1 Noetic), `MemAvailable: 2.2 GiB`, `Swap: 30 MiB used`.
- **Sensors**:
  - **Xinming R258** (`M4.51L`, `NU4100A0`, chest-mounted horizontal): USB 3.0 (`5000 Mbps`, `bcdUSB 3.20`).
  - **Intel RealSense D435i** (head-mounted, `47.6°` downward pitch, FW `5.15.1.55`): existing `ffmpeg` RTSP stream occupies `/dev/video4` only; `/dev/video0` (`Z16` depth) was read directly via `v4l2-ctl` with **zero interruption** to RTSP or navigation.
  - **Livox MID-360**: running at ~10 Hz (`livox_frame`), untouched.

## 2. R258 Onboard 5-Mode Hardware Smoke Probe (`r258_cnn_mode_probe.cpp`)
With 7 pure `.bin` models from SDK `4.39` deployed to `/opt/Inuitive/InuDev/config/AI4100/cnn_bins/` and RGB Channel 8 active:

| Mode | `Init / Start` | Measured FPS (6/6 frames, 0 timeouts) | Output Observation | Phase 3 Gate |
| --- | :---: | :---: | --- | --- |
| `yolov7` (`eObjectDetectionYoloV7`) | PASS | `10.6 – 25.6 FPS` | `object=nonempty` (verified live detections) | **PASS** |
| `pose` (`ePoseDetection`) | PASS | `20.8 – 24.1 FPS` | Stable streaming, `pose=empty/0` in close-crop test (needs full-body frame check) | **PASS (pending full-body check)** |
| `hand` (`eHandDetection`) | PASS | `14.3 – 17.6 FPS` | Stable streaming, `hands=empty/0` (needs open-palm gesture check) | **PASS (pending gesture check)** |
| `yolact` (`eYolact`) | PASS | `4.78 FPS` | `1280×720`, `buf=5 MB`, but `GetSegmentationData()` null & `GetData()` all zeros | **HOLD (SDK runtime/output format investigation)** |
| `seg` (`eSegmentation`, ICNet) | PASS | `5.83 FPS` | `1280×720`, `buf=5 MB`, but `GetSegmentationData()` null & `GetData()` all zeros | **HOLD (SDK runtime/output format investigation)** |

### Critical Hardware Finding: Hot-Switch Limit
- Within a single `CInuSensor` session, the first 5 consecutive CNN mode loads succeeded (`5/5`), whereas the **6th hot-switch** consistently triggered `0x05000033` (`eTimeoutError`) and `0x0500000d` on `Stop/Terminate`.
- **Engineering Rule**: Production deployment must use **one CNN mode per driver launch (cold switch)** rather than frequent in-process hot-switching.

## 3. R258 vs D435i Baseline Comparison (Same Scene: Close People ~0.4 m + Chair ~1.6 m + Wall ~3.0 m)

| Dimension | Intel RealSense D435i (Head, 50 mm baseline) | Xinming R258 (Chest, 100 mm baseline) |
| --- | --- | --- |
| **Depth Resolution & Capture** | `848×480 Z16 @ 15 FPS` (`/dev/video0`, zero RTSP interruption) | `1280×720 mono16 @ 14.74 FPS` (aligned to RGB, USB 3.0) |
| **Close-Range (`< 0.5 m`) Valid Ratio** | **`68.7%`** (narrower 50 mm baseline → smaller near-field occlusion shadow) | **`57.1%`** (wider 100 mm baseline → wider left-edge stereo blind strip at `< 0.4 m`, matches V3.0 manual) |
| **Mid/Far-Range (`1.6–5.4 m`) Edge Sharpness** | Noticeable far-field blob noise on background walls (`3–5 m`) | Crisp depth boundaries on `1.6 m` chair, `3.0 m` wall, and `4.8–5.4 m` monitors |
| **Shutter Type** | Depth global shutter; **RGB rolling shutter** | **IR + RGB dual global shutter** (`3 ms` short exposure, brightness spread `0.7`) |
| **Onboard AI & Host Load** | None (AI requires Orin NX GPU/RAM) | **NU4100 onboard AI** (`0%` Orin NX GPU, `~52 MB` RAM, `~2.5%` CPU for full sidecar) |
| **Live 3D Fusion Output** | N/A | Verified live `/perception/tracked_objects_3d` in `base_link` (`source=1 LIDAR`, `14.74 Hz`) |

## 4. Pending Field Checks (Carry-over)
- Controlled tape-measure Z-axis RMSE at `1.0 / 1.5 / 2.0 m` with unobstructed flat target and 850 nm IR 4-state crosstalk matrix (D435i IR off vs on).
- Proceed to **Phase 2**: `FAST-Calib` / `direct_visual_lidar_calibration` rigid `torso_link` extrinsic refinement + chest `sparse_geom_supplement` (`ground_y_max_m=1.00`) in `base_link`.
