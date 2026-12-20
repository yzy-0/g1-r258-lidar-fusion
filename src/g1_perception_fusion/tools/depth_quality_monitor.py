#!/usr/bin/env python3
"""Opt-in ROS1 diagnostics only. No points, obstacle masks or clearance decisions.

Run from tools with python3 depth_quality_monitor.py _enabled:=true.
Read the two live d70e831 transforms. Report JSON on ~status even on dropout.
"""
import json
import math
import time

import numpy as np

from phase2_obstacle_compare import published_pose


PREFIX = "/phase2_d70e831"
BAND = .035
MIN_SUPPORT = .55


def transforms(fusion, geom):
    if (fusion["lidar_frame_id"] != "livox_frame" or
            fusion["output_frame_id"] != "base_link" or
            geom["output_frame_id"] != "base_link" or
            geom["apply_output_transform"] is not True):
        raise ValueError("invalid extrinsic frames")
    r = np.array(geom["optical_to_output_R"], float).reshape(3, 3)
    t = np.array(geom["optical_to_output_t"], float)
    if (not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or
            np.linalg.det(r) < .999 or r[0, 2] <= 0 or r[2, 1] >= 0 or
            t.shape != (3,) or not np.isfinite(t).all() or t[2] <= 0):
        raise ValueError("invalid optical transform")
    return published_pose(fusion), (r, t)


def lidar_plane(xyz, pose):
    """Fit z = ax + by + c in base_link, using only published MID-360 points."""
    rotation, translation = pose
    points = xyz @ rotation.T + translation
    x, y, z = points.T
    floor = points[(x > .6) & (x < 3.) & (abs(y) < 1.2) & (abs(z) < .10)]
    if len(floor) < 100:
        return None
    design = np.c_[floor[:, :2], np.ones(len(floor))]
    mask = np.ones(len(floor), bool)
    for _ in range(3):
        abc, _, rank, _ = np.linalg.lstsq(design[mask], floor[mask, 2], rcond=None)
        mask = abs(design @ abc - floor[:, 2]) <= BAND
        if rank != 3 or mask.sum() < 100 or mask.mean() < MIN_SUPPORT:
            return None
    a, b, c = abc
    if (math.hypot(a, b) > math.tan(math.radians(12)) or abs(c) > .08 or
            np.linalg.eigvalsh(np.cov(floor[mask, :2].T))[0] < .04):
        return None
    return abc, float(mask.mean())


def warning(reason):
    return dict(degraded=True, reasons=[reason], traversability="unknown")


def reference_metrics(plane):
    (a, b, c), support = plane
    return dict(tilt_deg=math.degrees(math.atan(math.hypot(a, b))),
                intercept_m=float(c), inlier_ratio=support)


def rgb_quality(rgb):
    if rgb is None:
        return None
    gray = rgb.astype(np.float32).mean(axis=2)
    gradient = np.maximum(abs(np.diff(gray, axis=0)[:, :-1]),
                          abs(np.diff(gray, axis=1)[:-1]))
    return dict(overexposed=float((gray >= 250).mean()),
                low_texture=float((gradient < 5).mean()))


def diagnose(depth_m, k, lidar_xyz, poses, rgb=None):
    """Report ratios per image third. Missing/far returns stay in the denominator."""
    h, w = depth_m.shape
    fx, fy, cx, cy = k
    if (h < 2 or w < 3 or not np.isfinite(k).all() or min(fx, fy) <= 0 or
            not (0 <= cx < w and 0 <= cy < h)):
        return warning("invalid_intrinsics")
    report = dict(degraded=True, traversability="unknown", reasons=[], zones={},
                  rgb=rgb_quality(rgb), lidar=None, ground=None)
    valid = np.isfinite(depth_m) & (depth_m >= .2) & (depth_m <= 3.)
    zones = dict(zip(("left", "center", "right"), np.array_split(np.arange(w), 3)))
    for name, cols in zones.items():
        report["zones"][name] = dict(valid_ratio=float(valid[:, cols].mean()))
    plane = lidar_plane(lidar_xyz, poses[0]) if lidar_xyz is not None else None
    if plane is None:
        report["reasons"].append("lidar_reference_invalid")
        return report

    (a, b, c), _ = plane
    report["lidar"] = reference_metrics(plane)
    # Predict the visible floor from rays alone, never from measured range.
    r, t = poses[1]
    u = (np.arange(w) - cx) / fx
    v = (np.arange(h)[:, None] - cy) / fy
    dx, dy, dz = (row[0]*u + row[1]*v + row[2] for row in r)
    denom = dz - a*dx - b*dy
    offset = t[2] - a*t[0] - b*t[1] - c
    expected = np.divide(-offset, denom, out=np.zeros_like(denom), where=denom < -1e-6)
    roi = ((expected >= .2) & (expected <= 3.) & (dx*expected + t[0] > .3)
           & (abs(dy*expected + t[1]) < 2.))
    residual = offset + denom * np.where(valid, depth_m, 0.)
    good = roi & valid & (abs(residual) <= BAND)
    errors = residual[roi & valid]
    count = int(roi.sum())
    report["ground"] = dict(expected_pixels=count, inliers=int(good.sum()),
                            inlier_ratio=float(good.sum()) / max(1, count),
                            bias_m=float(np.median(errors)) if errors.size else None,
                            p95_abs_m=float(np.percentile(abs(errors), 95)) if errors.size else None)
    for name, cols in zones.items():
        total = int(roi[:, cols].sum())
        hits = int(good[:, cols].sum())
        report["zones"][name].update(expected_pixels=total,
                                     ground_inlier_ratio=hits / max(1, total))
        if hits < 80 or hits < MIN_SUPPORT * total:
            report["reasons"].append("ground_unverified_" + name)
    report["degraded"] = bool(report["reasons"])
    return report


def fresh(sample, now, wall, max_age, reference=None):
    if sample is None:
        return False
    receipt, msg = sample
    stamp = msg.header.stamp.to_sec()
    return (stamp > 0 and 0 <= now - stamp <= max_age and 0 <= wall - receipt <= max_age
            and (reference is None or abs(stamp - reference) <= .12))


def read_lidar(lidar, now, wall, stamp=None):
    if fresh(lidar, now, wall, .5, stamp) and lidar[1].header.frame_id == "livox_frame":
        scan = lidar[1]
        if scan.point_num == len(scan.points) and scan.point_num:
            return np.array([(p.x, p.y, p.z) for p in scan.points])
    return None


def snapshot(samples, poses, now, wall):
    depth, info = samples.get("depth"), samples.get("info")
    if not fresh(depth, now, wall, .25):
        result = warning("depth_missing_or_stale")
        xyz = read_lidar(samples.get("lidar"), now, wall)
        plane = lidar_plane(xyz, poses[0]) if xyz is not None else None
        if plane is None:
            result["reasons"].append("lidar_reference_invalid")
        else:
            result["lidar"] = reference_metrics(plane)
        return result
    m = depth[1]
    h, w = m.height, m.width
    stamp = m.header.stamp.to_sec()
    if (not info or (info[1].height, info[1].width) != (h, w) or
            m.encoding not in ("16UC1", "mono16") or m.is_bigendian or m.step != w*2):
        return warning("invalid_depth_or_camera_info")
    k = info[1].K
    depth_m = np.frombuffer(m.data, "<u2").reshape(h, w).astype(np.float32) * .001
    xyz = read_lidar(samples.get("lidar"), now, wall, stamp)
    color = samples.get("color")
    rgb = None
    if fresh(color, now, wall, .25, stamp):
        image = color[1]
        if (image.encoding in ("rgb8", "bgr8") and image.step == w*3 and
                (image.height, image.width, len(image.data)) == (h, w, h*w*3)):
            rgb = np.frombuffer(image.data, np.uint8).reshape(h, w, 3)
    result = diagnose(depth_m, (k[0], k[4], k[2], k[5]), xyz, poses, rgb)
    result["depth_stamp_s"] = stamp
    return result


def main():
    import rospy
    rospy.init_node("depth_quality_monitor")
    if rospy.get_param("~enabled", False) is not True:
        return
    from livox_ros_driver2.msg import CustomMsg
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    pub = rospy.Publisher("~status", String, queue_size=1)
    samples = {}

    def receive(msg, key):
        samples[key] = (time.monotonic(), msg)

    for key, topic, cls in (
        ("depth", "/camera/aligned_depth_to_color/image_raw", Image),
        ("info", "/camera/color/camera_info", CameraInfo),
        ("color", "/camera/color/image_raw", Image),
        ("lidar", "/livox/lidar", CustomMsg),
    ):
        rospy.Subscriber(topic, cls, receive, callback_args=key, queue_size=1, buff_size=8388608)
    poses = None
    while not rospy.is_shutdown():
        try:
            if poses is None:
                poses = transforms(rospy.get_param(PREFIX + "/fusion/semantic_lidar_fusion_node"),
                                   rospy.get_param(PREFIX + "/geom/sparse_geom_node"))
            result = snapshot(samples.copy(), poses, rospy.get_time(), time.monotonic())
            data = json.dumps(result, allow_nan=False)
        except Exception as exc:
            rospy.logwarn_throttle(5, "Depth quality unavailable: %s", exc)
            data = json.dumps(warning("invalid_input_or_config"))
        pub.publish(data)
        time.sleep(.2)


if __name__ == "__main__":
    main()
