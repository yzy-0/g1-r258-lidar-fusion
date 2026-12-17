#!/usr/bin/env python3
"""Offline robust MID-360 to R258 depth-camera 6-DoF extrinsic refinement (pure NumPy + rosbag)."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import rosbag
import yaml

LIDAR = "/livox/lidar"
DEPTH = "/camera/aligned_depth_to_color/image_raw"
INFO = "/camera/color/camera_info"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "r258_chest_extrinsics.yaml"
ROTATION_ORTHOGONALITY_TOL = 1e-2
ROTATION_DETERMINANT_TOL = 1e-2
CAD_R = np.array(
    [[0.0, 1.0, 0.0],
     [0.040132, 0.0, 0.999194],
     [0.999194, 0.0, -0.040132]],
    dtype=float,
)
# Ensure exact SO(3) projection of CAD prior.
_u, _, _vt = np.linalg.svd(CAD_R)
CAD_R = _u @ _vt
if np.linalg.det(CAD_R) < 0:
    _u[:, -1] *= -1.0
    CAD_R = _u @ _vt
CAD_T = np.array([0.0, -0.18, -0.102], dtype=float)


def rotvec_to_matrix(rv):
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        kx, ky, kz = rv
        return np.array(
            [[1.0, -kz, ky],
             [kz, 1.0, -kx],
             [-ky, kx, 1.0]],
            dtype=float,
        )
    k = rv / theta
    kx, ky, kz = k
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def matrix_to_rotvec(R):
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if abs(np.pi - theta) < 1e-5:
        # Near pi: extract axis from diagonal of (R + I) / 2.
        diag = np.maximum(0.0, (np.diag(R) + 1.0) * 0.5)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and R[idx, j] < 0:
                axis[j] = -axis[j]
        norm = np.linalg.norm(axis)
        return (axis / norm) * theta if norm > 1e-12 else np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    return axis * theta


def rotation_angle_rad(R1, R2):
    rel = R1.T @ R2
    tr = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.arccos(tr))


def _msg_stamp(msg, bag_stamp):
    hdr = getattr(msg, "header", None)
    if hdr is not None and hdr.stamp.to_sec() > 0.0:
        return hdr.stamp.to_sec()
    return bag_stamp.to_sec()


def validate_rotation(rotation):
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("extrinsics_R must be a finite 3x3 matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        max_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        determinant = float(np.linalg.det(rotation))
    if (not 0.0 <= max_error <= ROTATION_ORTHOGONALITY_TOL or
            not 1.0 - ROTATION_DETERMINANT_TOL < determinant < 1.0 + ROTATION_DETERMINANT_TOL):
        raise ValueError(f"extrinsics_R is not SO(3): max|R^T R - I|={max_error}, det(R)={determinant}")


def load_frames(path, lidar_frame_id, sync_tol_s=0.10, max_points_per_frame=1500):
    """Extract synchronized (lidar_xyz, depth_m, intrinsics) tuples from a rosbag."""
    latest_info = None
    lidar_buf = []
    depth_buf = []
    with rosbag.Bag(path) as bag:
        for topic, msg, bag_stamp in bag.read_messages(topics=[LIDAR, DEPTH, INFO]):
            t_s = _msg_stamp(msg, bag_stamp)
            if topic == INFO:
                if msg.K[0] > 0.0 and msg.K[4] > 0.0:
                    latest_info = np.array([msg.K[0], msg.K[4], msg.K[2], msg.K[5]], dtype=float)
            elif topic == LIDAR:
                if msg.header.frame_id != lidar_frame_id:
                    raise ValueError(f"{path}: {LIDAR} frame_id {msg.header.frame_id!r}, expected {lidar_frame_id!r}")
                pts = np.array(
                    [(p.x, p.y, p.z) for p in msg.points
                     if np.isfinite(p.x) and np.isfinite(p.y) and np.isfinite(p.z)],
                    dtype=float,
                )
                if pts.size:
                    lidar_buf.append((t_s, pts))
            elif topic == DEPTH:
                raw = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
                depth_m = raw[:, :msg.width].astype(np.float32) * 0.001
                depth_buf.append((t_s, depth_m))

    if latest_info is None or not lidar_buf or not depth_buf:
        return []

    depth_times = np.array([d[0] for d in depth_buf], dtype=float)
    matched = []
    for t_l, pts in lidar_buf:
        idx = int(np.argmin(np.abs(depth_times - t_l)))
        if abs(depth_times[idx] - t_l) > sync_tol_s:
            continue
        depth_m = depth_buf[idx][1]
        cam0 = pts @ CAD_R.T + CAD_T
        z0 = cam0[:, 2]
        keep = (z0 > 0.25) & (z0 < 8.5)
        if not np.any(keep):
            continue
        pts_k = pts[keep]
        cam_k = cam0[keep]
        z_k = cam_k[:, 2]
        u0 = latest_info[0] * cam_k[:, 0] / z_k + latest_info[2]
        v0 = latest_info[1] * cam_k[:, 1] / z_k + latest_info[3]
        h, w = depth_m.shape
        in_fov = (u0 >= 10.0) & (u0 < w - 11.0) & (v0 >= 10.0) & (v0 < h - 11.0)
        pts_k = pts_k[in_fov]
        if pts_k.shape[0] == 0:
            continue
        u_i = np.rint(u0[in_fov]).astype(int)
        v_i = np.rint(v0[in_fov]).astype(int)
        d0 = depth_m[v_i, u_i]
        has_d = (d0 > 0.25) & (d0 < 8.5)
        pts_k = pts_k[has_d]
        if pts_k.shape[0] == 0:
            continue
        if pts_k.shape[0] > max_points_per_frame:
            step = max(1, pts_k.shape[0] // max_points_per_frame)
            pts_k = pts_k[::step][:max_points_per_frame]
        matched.append((pts_k, depth_m, latest_info))
    return matched


def bilinear_depth(depth_m, u, v):
    """Smooth bilinear depth lookup; returns (depth_val, valid_mask)."""
    h, w = depth_m.shape
    u0 = np.floor(u).astype(int)
    v0 = np.floor(v).astype(int)
    in_bounds = (u0 >= 0) & (u0 < w - 1) & (v0 >= 0) & (v0 < h - 1)
    u0_c = np.clip(u0, 0, w - 2)
    v0_c = np.clip(v0, 0, h - 2)
    du = np.clip(u - u0_c, 0.0, 1.0)
    dv = np.clip(v - v0_c, 0.0, 1.0)

    d00 = depth_m[v0_c, u0_c]
    d10 = depth_m[v0_c, u0_c + 1]
    d01 = depth_m[v0_c + 1, u0_c]
    d11 = depth_m[v0_c + 1, u0_c + 1]

    d_min = np.minimum(np.minimum(d00, d10), np.minimum(d01, d11))
    d_max = np.maximum(np.maximum(d00, d10), np.maximum(d01, d11))
    valid = in_bounds & (d_min > 0.2) & (d_max < 9.0) & ((d_max - d_min) < 0.25)
    interp = (
        (1.0 - du) * (1.0 - dv) * d00
        + du * (1.0 - dv) * d10
        + (1.0 - du) * dv * d01
        + du * dv * d11
    )
    return interp, valid


def eval_residuals(R, t, samples):
    """Return (residuals, valid_mask) stacked across all frames."""
    res_list = []
    val_list = []
    for points, depth_m, k in samples:
        cam = points @ R.T + t
        z = cam[:, 2]
        z_safe = np.where(z > 0.1, z, 0.1)
        u = k[0] * cam[:, 0] / z_safe + k[2]
        v = k[1] * cam[:, 1] / z_safe + k[3]
        obs, valid = bilinear_depth(depth_m, u, v)
        valid = valid & (z > 0.2) & (z < 9.0)
        res_list.append(np.where(valid, z - obs, 0.0))
        val_list.append(valid)
    return np.concatenate(res_list), np.concatenate(val_list)


def huber_cost(res, valid, delta=0.05):
    if not np.any(valid):
        return float("inf")
    a = np.abs(res[valid])
    quad = np.minimum(a, delta)
    lin = a - quad
    return float(np.mean(0.5 * quad * quad + delta * lin))


def optimize_pose(R_init, t_init, samples, huber_delta=0.05, max_iters=60):
    """Damped Gauss-Newton (Levenberg-Marquardt) with Huber IRLS on SO(3) x R^3."""
    R = R_init.copy()
    t = t_init.copy()
    lam = 1e-2
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4], dtype=float)

    r0, v0 = eval_residuals(R, t, samples)
    cost0 = huber_cost(r0, v0, huber_delta)

    for _ in range(max_iters):
        if not np.any(v0):
            break
        J = np.zeros((r0.shape[0], 6), dtype=float)
        v_all = v0.copy()
        for j in range(6):
            if j < 3:
                drv = np.zeros(3)
                drv[j] = eps[j]
                rj, vj = eval_residuals(rotvec_to_matrix(drv) @ R, t, samples)
            else:
                dt = np.zeros(3)
                dt[j - 3] = eps[j]
                rj, vj = eval_residuals(R, t + dt, samples)
            v_all &= vj
            J[:, j] = (rj - r0) / eps[j]

        if not np.any(v_all):
            break
        rv = r0[v_all]
        Jv = J[v_all]
        abs_r = np.abs(rv)
        w = np.where(abs_r <= huber_delta, 1.0, huber_delta / np.maximum(abs_r, 1e-12))

        H = Jv.T @ (w[:, None] * Jv)
        g = Jv.T @ (w * rv)
        diag = np.maximum(np.diag(H), 1e-6)

        accepted = False
        for _ in range(8):
            try:
                step = -np.linalg.solve(H + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            # Clamp single step for stability.
            step[:3] = np.clip(step[:3], -0.05, 0.05)
            step[3:] = np.clip(step[3:], -0.05, 0.05)
            R_cand = rotvec_to_matrix(step[:3]) @ R
            t_cand = t + step[3:]
            # Keep within +/- 15 deg and +/- 0.25 m of CAD prior.
            if rotation_angle_rad(R_cand, CAD_R) > np.deg2rad(15.0) or np.linalg.norm(t_cand - CAD_T) > 0.25:
                lam *= 5.0
                continue
            rc, vc = eval_residuals(R_cand, t_cand, samples)
            costc = huber_cost(rc, vc, huber_delta)
            if costc < cost0:
                R, t, r0, v0, cost0 = R_cand, t_cand, rc, vc, costc
                lam = max(lam * 0.5, 1e-6)
                accepted = True
                if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:]) < 1e-5:
                    return R, t
                break
            lam = min(lam * 5.0, 1e6)
        if not accepted:
            break
    return R, t


def main():
    parser = argparse.ArgumentParser(
        description="Offline 6-DoF MID-360 to R258 depth extrinsic refinement (pure NumPy)."
    )
    parser.add_argument("--bags", nargs="+", required=True, help="One or more ROS1 bag files")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML containing lidar_frame_id (default: %(default)s)")
    parser.add_argument("--lidar-frame-id", help="Override the expected lidar_frame_id from YAML")
    parser.add_argument(
        "--holdout-last",
        action="store_true",
        help="Use the last bag as independent holdout test set (when >=2 bags provided)",
    )
    parser.add_argument(
        "--sync-tol", type=float, default=0.10, help="LiDAR-depth max sync diff in seconds"
    )
    parser.add_argument(
        "--max-frames-per-bag",
        type=int,
        default=15,
        help="Subsample frames per bag to keep optimization fast",
    )
    args = parser.parse_args()
    lidar_frame_id = args.lidar_frame_id
    if lidar_frame_id is None:
        try:
            with args.config.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
        except (OSError, yaml.YAMLError) as exc:
            parser.error(f"cannot read {args.config}: {exc}")
        lidar_frame_id = config.get("lidar_frame_id") if isinstance(config, dict) else None
    if not isinstance(lidar_frame_id, str) or not lidar_frame_id.strip():
        parser.error("lidar_frame_id must be a nonempty string")

    groups = []
    for path in args.bags:
        try:
            fr = load_frames(path, lidar_frame_id, sync_tol_s=args.sync_tol)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if len(fr) > args.max_frames_per_bag:
            idx = np.linspace(0, len(fr) - 1, args.max_frames_per_bag, dtype=int)
            fr = [fr[i] for i in idx]
        groups.append(fr)

    if not groups or any(not g for g in groups):
        raise SystemExit("No synchronized usable frames in one or more bags")

    if len(groups) == 1:
        split = max(1, int(len(groups[0]) * 0.75))
        train, test = groups[0][:split], groups[0][split:]
    elif args.holdout_last:
        train, test = sum(groups[:-1], []), groups[-1]
    else:
        all_frames = sum(groups, [])
        split = max(1, int(len(all_frames) * 0.75))
        train, test = all_frames[:split], all_frames[split:]

    if not train or not test:
        raise SystemExit("Need nonempty optimization and independent test splits")

    cad_res, cad_val = eval_residuals(CAD_R, CAD_T, test)
    cad_abs = np.abs(cad_res[cad_val]) if np.any(cad_val) else np.array([np.inf])

    starts = [(CAD_R.copy(), CAD_T.copy())]
    rng = random.Random(258)
    for _ in range(2):
        axis = np.array([rng.uniform(-1.0, 1.0) for _ in range(3)], dtype=float)
        axis /= np.linalg.norm(axis)
        angle_rad = np.deg2rad(rng.uniform(-3.0, 3.0))
        R_p = rotvec_to_matrix(axis * angle_rad) @ CAD_R
        t_p = CAD_T + np.array([rng.uniform(-0.05, 0.05) for _ in range(3)], dtype=float)
        starts.append((R_p, t_p))

    fits = [optimize_pose(R_i, t_i, train) for R_i, t_i in starts]

    def train_med(pair):
        r, v = eval_residuals(pair[0], pair[1], train)
        return float(np.median(np.abs(r[v]))) if np.any(v) else float("inf")

    best_R, best_t = min(fits, key=train_med)
    test_res, test_val = eval_residuals(best_R, best_t, test)
    test_abs = np.abs(test_res[test_val]) if np.any(test_val) else np.array([np.inf])

    dt_max = max(float(np.linalg.norm(t_f - best_t)) for _, t_f in fits)
    dr_max_deg = max(float(np.rad2deg(rotation_angle_rad(R_f, best_R))) for R_f, _ in fits)

    cad_med = float(np.median(cad_abs))
    cad_p95 = float(np.percentile(cad_abs, 95))
    median = float(np.median(test_abs))
    p95 = float(np.percentile(test_abs, 95))
    passed = (median <= 0.05) and (p95 <= 0.10) and (dt_max <= 0.03) and (dr_max_deg <= 1.0)

    print(f"train_frames: {len(train)}")
    print(f"test_frames: {len(test)}")
    print(f"cad_holdout_abs_med_m: {cad_med:.6f}")
    print(f"cad_holdout_P95_m: {cad_p95:.6f}")
    export_rotation = [f"{value:.9g}" for value in best_R.ravel()]
    try:
        validate_rotation(np.array(export_rotation, dtype=float).reshape(3, 3))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print("extrinsics_R: [" + ", ".join(export_rotation) + "]")
    print("extrinsics_t: [" + ", ".join(f"{x:.9g}" for x in best_t) + "]")
    print(f"holdout_abs_med_m: {median:.6f}")
    print(f"holdout_P95_m: {p95:.6f}")
    print(f"multi_start_max_dt_m: {dt_max:.6f}")
    print(f"multi_start_max_dR_deg: {dr_max_deg:.6f}")
    print(f"phase2_pass: {str(passed).lower()}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
