#!/usr/bin/env python3
"""Offline robust MID-360 to R258 depth-camera 6-DoF extrinsic refinement (pure NumPy + rosbag)."""
import argparse
from bisect import bisect_left
import random
import sys
from pathlib import Path

import numpy as np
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
    raise ValueError("missing or zero acquisition timestamp")


def validate_rotation(rotation):
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("extrinsics_R must be a finite 3x3 matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        max_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        determinant = float(np.linalg.det(rotation))
    if (not 0.0 <= max_error <= ROTATION_ORTHOGONALITY_TOL or
            not 1.0 - ROTATION_DETERMINANT_TOL < determinant < 1.0 + ROTATION_DETERMINANT_TOL):
        raise ValueError(f"extrinsics_R is not SO(3): max|R^T R - I|={max_error}, det(R)={determinant}")


def read_prior(config):
    """Validate before removing small rounding errors from a YAML rotation."""
    if not isinstance(config, dict):
        raise ValueError("expected an extrinsics mapping")
    rotation = np.asarray(config["extrinsics_R"], dtype=float).reshape(3, 3)
    translation = np.asarray(config["extrinsics_t"], dtype=float)
    validate_rotation(rotation)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("extrinsics_t must contain three finite numbers")
    u, _, vt = np.linalg.svd(rotation)
    return u @ vt, translation


def load_frames(path, lidar_frame_id, sync_tol_s=0.10, max_points_per_frame=1500,
                max_frames=15, *, prior_R=CAD_R, prior_t=CAD_T):
    """Select timestamps first, then decode only a bounded set of paired frames."""
    import rosbag

    latest_info = None
    info_shape = None
    lidar_times = []
    depth_times = []
    with rosbag.Bag(path) as bag:
        for topic, msg, bag_stamp in bag.read_messages(topics=[LIDAR, DEPTH, INFO]):
            t_s = _msg_stamp(msg, bag_stamp)
            if topic == INFO:
                if msg.K[0] > 0.0 and msg.K[4] > 0.0:
                    current = np.array([msg.K[0], msg.K[4], msg.K[2], msg.K[5]], dtype=float)
                    if latest_info is not None and (not np.array_equal(current, latest_info) or
                                                     info_shape != (msg.height, msg.width)):
                        raise ValueError(f"{path}: changing CameraInfo is unsupported")
                    latest_info = current
                    info_shape = (msg.height, msg.width)
            elif topic == LIDAR:
                if msg.header.frame_id != lidar_frame_id:
                    raise ValueError(f"{path}: {LIDAR} frame_id {msg.header.frame_id!r}, expected {lidar_frame_id!r}")
                lidar_times.append(t_s)
            elif topic == DEPTH:
                if (msg.encoding not in ("mono16", "16UC1") or msg.is_bigendian or
                        msg.height <= 0 or msg.width <= 0 or msg.step < msg.width * 2 or
                        msg.step % 2 or len(msg.data) != msg.height * msg.step):
                    raise ValueError(f"{path}: unsupported or malformed millimetre depth image")
                depth_times.append(t_s)

    if latest_info is None or not lidar_times or not depth_times:
        return []
    if not np.all(np.isfinite(latest_info)):
        raise ValueError(f"{path}: nonfinite intrinsics")
    ordered_depth = sorted((stamp, index) for index, stamp in enumerate(depth_times))
    ordered_times = [row[0] for row in ordered_depth]
    pairs = []
    for lidar_index, stamp in enumerate(lidar_times):
        index = bisect_left(ordered_times, stamp)
        candidates = ordered_depth[max(0, index - 1):index + 1]
        depth_stamp, depth_index = min(candidates, key=lambda row: abs(row[0] - stamp))
        if abs(depth_stamp - stamp) <= sync_tol_s:
            pairs.append((lidar_index, depth_index))
    if len(pairs) > max_frames:
        pairs = [pairs[index] for index in np.linspace(0, len(pairs) - 1, max_frames, dtype=int)]
    selected_lidar = {pair[0] for pair in pairs}
    selected_depth = {pair[1] for pair in pairs}
    lidar_buf, depth_buf = {}, {}
    counters = {LIDAR: 0, DEPTH: 0}
    with rosbag.Bag(path) as bag:
        for topic, msg, _ in bag.read_messages(topics=[LIDAR, DEPTH]):
            index = counters[topic]
            counters[topic] += 1
            if topic == LIDAR and index in selected_lidar:
                lidar_buf[index] = np.array([(p.x, p.y, p.z) for p in msg.points
                                             if np.isfinite(p.x) and np.isfinite(p.y) and np.isfinite(p.z)],
                                            dtype=float).reshape(-1, 3)
            elif topic == DEPTH and index in selected_depth:
                if (msg.height, msg.width) != info_shape:
                    raise ValueError(f"{path}: depth dimensions disagree with CameraInfo")
                raw = np.frombuffer(msg.data, dtype='<u2').reshape(msg.height, msg.step // 2)
                depth_buf[index] = raw[:, :msg.width].astype(np.float32) * 0.001

    matched = []
    for lidar_index, depth_index in pairs:
        pts = lidar_buf[lidar_index]
        if not pts.size:
            continue
        depth_m = depth_buf[depth_index]
        cam0 = pts @ prior_R.T + prior_t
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


def optimize_pose(R_init, t_init, samples, huber_delta=0.05, max_iters=60, *,
                  prior_R=CAD_R, prior_t=CAD_T):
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
            if rotation_angle_rad(R_cand, prior_R) > np.deg2rad(15.0) or np.linalg.norm(t_cand - prior_t) > 0.25:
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
                        help="YAML with lidar_frame_id, extrinsics_R and extrinsics_t (default: %(default)s)")
    parser.add_argument("--lidar-frame-id", help="Override the expected lidar_frame_id from YAML")
    parser.add_argument(
        "--holdout-last",
        action="store_true",
        help="Use the last bag as independent holdout test set (requires >=2 distinct bags)",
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
    if args.max_frames_per_bag < 1 or not np.isfinite(args.sync_tol) or args.sync_tol < 0:
        parser.error("positive max-frames-per-bag and nonnegative finite sync-tol required")
    bag_paths = [Path(path).resolve() for path in args.bags]
    if args.holdout_last and (len(bag_paths) < 2 or bag_paths[-1] in bag_paths[:-1]):
        parser.error("--holdout-last requires a separate final bag absent from training paths")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        prior_R, prior_t = read_prior(config)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"cannot load extrinsics from {args.config}: {exc}")
    lidar_frame_id = args.lidar_frame_id if args.lidar_frame_id is not None else config.get("lidar_frame_id")
    if not isinstance(lidar_frame_id, str) or not lidar_frame_id.strip():
        parser.error("lidar_frame_id must be a nonempty string")

    groups = []
    for path in args.bags:
        try:
            fr = load_frames(path, lidar_frame_id, sync_tol_s=args.sync_tol,
                             max_frames=args.max_frames_per_bag, prior_R=prior_R, prior_t=prior_t)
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

    cad_res, cad_val = eval_residuals(prior_R, prior_t, test)
    cad_abs = np.abs(cad_res[cad_val]) if np.any(cad_val) else np.array([np.inf])

    starts = [(prior_R.copy(), prior_t.copy())]
    rng = random.Random(258)
    for _ in range(2):
        axis = np.array([rng.uniform(-1.0, 1.0) for _ in range(3)], dtype=float)
        axis /= np.linalg.norm(axis)
        angle_rad = np.deg2rad(rng.uniform(-3.0, 3.0))
        R_p = rotvec_to_matrix(axis * angle_rad) @ prior_R
        t_p = prior_t + np.array([rng.uniform(-0.05, 0.05) for _ in range(3)], dtype=float)
        starts.append((R_p, t_p))

    fits = [optimize_pose(R_i, t_i, train, prior_R=prior_R, prior_t=prior_t) for R_i, t_i in starts]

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
    print(f"holdout_total_candidates: {len(test_val)}")
    print(f"cad_holdout_valid_candidates: {int(np.count_nonzero(cad_val))}")
    print(f"fit_holdout_valid_candidates: {int(np.count_nonzero(test_val))}")
    common = cad_val & test_val
    print(f"common_holdout_valid_candidates: {int(np.count_nonzero(common))}")
    if np.any(common):
        print(f"cad_common_holdout_P95_m: {float(np.percentile(np.abs(cad_res[common]), 95)):.6f}")
        print(f"fit_common_holdout_P95_m: {float(np.percentile(np.abs(test_res[common]), 95)):.6f}")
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
