#!/usr/bin/env python3
"""Read-only ROS1 segment probe. No images, bags, control or speech output."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
import time

import numpy as np

from phase2_obstacle_compare import published_pose, voxel_keys

NS = 10**9
PREFIX = '/phase2_d70e831'


def timing(start, end, depth, status, clouds, memory):
    """Use acquisition timestamps for runs and the first callback for latency."""
    stamps = [k for k in depth if start <= k < end]
    if len(stamps) < 2 or not memory or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError('missing depth/memory or non-monotonic capture clock')
    counts = Counter()
    latencies = []
    longest = run = 0
    for k, next_k in zip(stamps, stamps[1:] + [end]):
        mode = status.get(k, 'MISSING')
        counts[mode] += 1
        run = run + next_k - k if mode == 'PRIOR' else 0
        longest = max(longest, run)
        if k in clouds:
            latencies.append(clouds[k][0] - k)
    n = len(stamps)
    good = counts['FIT'] + counts['HELD']
    gap = max(b - a for a, b in zip([start] + stamps, stamps + [end]))
    p95 = float(np.percentile(latencies, 95)) / 1e6 if latencies else None
    complete = (good + counts['PRIOR'] == n and len(latencies) == n
                and min(latencies) >= 0 and gap <= 250_000_000)
    return dict(depth_frames=n, matched_outputs=len(latencies), states=dict(counts),
                fit_held_pct=100 * good / n, longest_prior_s=longest / NS,
                max_depth_gap_ms=gap / 1e6, p95_ms=p95, min_available_gib=min(memory),
                warn_memory=min(memory) < 2, complete=complete,
                timing_ground_memory_ok=complete and good * 100 >= 95 * n
                and longest <= NS // 2 and p95 <= 150 and min(memory) >= 1.5)


def pose_at(odom, stamps, k):
    i = bisect_right(stamps, k)
    if not 0 < i < len(stamps) or stamps[i] - stamps[i-1] > 250_000_000:
        raise ValueError('odometry not bracketing acquisition')
    a, b = odom[i-1], odom[i]
    t = (k - a[0]) / (b[0] - a[0])
    angle = math.remainder(b[3] - a[3], 2 * math.pi)
    return a[1] + t*(b[1]-a[1]), a[2] + t*(b[2]-a[2]), a[3] + t*angle


def occupied(points, pose, roi):
    """map XY, leveled base_link Z. Use only on level ground."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    world = points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, 0]
    return voxel_keys(world, roi, .05)


def occupancy(scans, clouds, odom, roi, scene, corridor=False):
    stamps = [row[0] for row in odom]
    keys = sorted(clouds)
    if not scans or not keys:
        raise ValueError('missing LiDAR or supplement')
    hits = combined = missing = 0
    for k, points in scans:
        pose = (0, 0, 0) if corridor else pose_at(odom, stamps, k)
        lidar = occupied(points, pose, roi)
        i = bisect_right(keys, k) - 1
        extra = set()
        if i >= 0 and k - keys[i] <= 120_000_000:
            j = keys[i]
            extra = occupied(clouds[j][1], pose_at(odom, stamps, j), roi)
        else:
            missing += 1
        hits += len(lidar) >= 3
        combined += len(lidar | extra) >= 3
    n = len(scans)
    result = dict(scans=n, missing_pairs=missing, roi=roi, lidar_hits=hits, combined_hits=combined,
                  roi_frame='base_link' if corridor else 'map_xy')
    if scene == 'empty':
        result.update(false_positive_scans=combined)
    else:
        result.update(lidar_misses=n-hits, supplemented_misses=n-combined,
                      reduction_pct=100*(combined-hits)/(n-hits) if n > hits else None)
    return result


def motion(odom, start, end):
    ts = [r[0] for r in odom]
    if len(ts) < 2 or any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError('missing or non-monotonic odometry')
    xy = np.array([pose_at(odom, ts, k) for k in range(start, end, NS//10)])
    delta = np.linalg.norm(xy[5:, :2] - xy[:-5, :2], axis=1)
    return dict(max_speed_500ms_mps=float(delta.max()*2),
                yaw_span_deg=float(np.ptp(np.unwrap(xy[:, 2]))*180/math.pi),
                max_displacement_m=float(np.linalg.norm(xy[:, :2]-xy[0, :2], axis=1).max()))


def issues(r):
    """Reject unusable windows. Absence of issues is not route acceptance."""
    flags = sorted(r['errors'])
    if not r['complete']:
        flags.append('incomplete')
    if r['fit_held_pct'] < 95 or r['longest_prior_s'] > .5:
        flags.append('ground')
    if r['p95_ms'] is None or r['p95_ms'] > 150:
        flags.append('latency')
    if r['min_available_gib'] < 1.5:
        flags.append('memory')
    if r['max_speed_500ms_mps'] > .8:
        flags.append('speed')
    # Exclude noise-only traces, without claiming to classify an entire manoeuvre.
    if r['segment'] == 'turn' and r['yaw_span_deg'] < 5:
        flags.append('no_clear_turn')
    if r['segment'] in ('straight', 'stop-go', 'low') and r['max_displacement_m'] < .1:
        flags.append('no_clear_translation')
    if r.get('missing_pairs'):
        flags.append('unpaired_scans')
    if r.get('false_positive_scans'):
        flags.append('empty_hits')
    if r['scene'] == 'target':
        if r['reduction_pct'] is None:
            flags.append('zero_baseline_misses')
        elif r['reduction_pct'] < 20:
            flags.append('insufficient_reduction')
    return flags


def collect(args):
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, PointCloud2
    from std_msgs.msg import String

    rospy.init_node('phase4_sidecar_probe', anonymous=True, disable_rosout=True)
    if rospy.get_param('/use_sim_time', False):
        raise ValueError('live ROS clock required')
    depth, odom, scans, memory, errors = [], [], [], [], []
    status, clouds = {}, {}

    def on_status(m):
        fields = dict(v.split('=', 1) for v in m.data.split() if '=' in v)
        k = int(fields.get('stamp_ns', '0'))
        if fields.get('status') != 'OK' or k <= 0:
            errors.append('invalid or stale status')
            return
        status.setdefault(k, fields.get('ground', 'UNKNOWN'))

    def on_cloud(m):
        received = rospy.Time.now().to_nsec()
        if m.header.frame_id != 'base_link':
            errors.append('unexpected cloud frame')
            return
        p = None
        if args.roi:
            if (m.point_step != 12 or m.is_bigendian or m.height != 1 or
                    [(f.name, f.offset, f.datatype) for f in m.fields] !=
                    [('x', 0, 7), ('y', 4, 7), ('z', 8, 7)]):
                errors.append('unexpected XYZ format')
                return
            p = np.frombuffer(m.data, '<f4').reshape(-1, 3)
        clouds.setdefault(m.header.stamp.to_nsec(), (received, p))

    def on_odom(m):
        if m.header.frame_id != 'map' or m.child_frame_id != 'base_link':
            errors.append('unexpected odometry frame')
            return
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        odom.append((m.header.stamp.to_nsec(), p.x, p.y, yaw))

    subs = [rospy.Subscriber(PREFIX + '/status', String, on_status),
            rospy.Subscriber(PREFIX + '/points', PointCloud2, on_cloud),
            rospy.Subscriber('/odom', Odometry, on_odom),
            rospy.Subscriber('/camera/aligned_depth_to_color/image_raw', Image,
                             lambda m: depth.append(m.header.stamp.to_nsec()),
                             buff_size=4194304, queue_size=2)]
    if args.roi:
        from livox_ros_driver2.msg import CustomMsg
        config = rospy.get_param(PREFIX + '/fusion/semantic_lidar_fusion_node')
        r, t = published_pose(config)

        def on_lidar(m):
            if m.header.frame_id != 'livox_frame' or not m.points:
                errors.append('invalid LiDAR')
                return
            a = np.array([(p.x, p.y, p.z) for p in m.points], dtype=np.float32)
            scans.append((m.header.stamp.to_nsec(), (a @ r.T + t).astype(np.float32)))

        subs.append(rospy.Subscriber('/livox/lidar', CustomMsg, on_lidar,
                                     queue_size=3, buff_size=2097152))
    time.sleep(1)
    if args.segment != 'static':
        recent = list(status.items())[-8:]
        if (len(recent) < 8 or errors
                or not 0 <= rospy.Time.now().to_nsec() - recent[-1][0] <= 250_000_000
                or any(mode not in ('FIT', 'HELD') for _, mode in recent)):
            raise SystemExit('NOT READY: verify camera orientation and ground in static mode')
    start = rospy.Time.now().to_nsec()
    end = start + args.seconds*NS
    print('sampling', args.segment, args.seconds, flush=True)
    until = time.monotonic() + args.seconds + .6
    warned = False
    while time.monotonic() < until and not rospy.is_shutdown():
        with open('/proc/meminfo') as stream:
            mem = int(next(line for line in stream if line.startswith('MemAvailable:')).split()[1])
        memory.append(mem / 1048576)
        if len(memory) == 1 or (memory[-1] < 2 <= memory[-2]):
            print('WARNING' if memory[-1] < 2 else 'INFO',
                  'MemAvailable GiB', round(memory[-1], 3), flush=True)
        if not warned and status:
            last = next(reversed(status))
            if (rospy.Time.now().to_nsec() - last > 500_000_000
                    or all(s == 'PRIOR' for s in list(status.values())[-9:])):
                print('WARNING: check view, stale status or sustained PRIOR', flush=True)
                warned = True
        time.sleep(.1)
    for sub in subs:
        sub.unregister()
    report = timing(start, end, depth, status, clouds, memory)
    report.update(segment=args.segment, scene=args.scene, duration_s=args.seconds,
                  errors=dict(Counter(errors)), **motion(odom, start, end))
    if args.roi:
        selected = [(k, a) for k, a in scans if start <= k < end]
        times = [start] + [k for k, _ in selected] + [end]
        if (any(b-a > 250_000_000 for a, b in zip(times, times[1:]))
                or any(b <= a for a, b in zip(times[1:-1], times[2:-1]))):
            raise ValueError('LiDAR clock or coverage gap')
        report.update(occupancy(selected, clouds, odom, args.roi, args.scene, args.corridor))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', required=True, choices=['static', 'straight', 'stop-go', 'turn', 'low'])
    parser.add_argument('--seconds', type=int, default=10)
    parser.add_argument('--scene', choices=['unlabelled', 'empty', 'target'], default='unlabelled')
    parser.add_argument('--corridor', action='store_true', help='empty moving base_link ROI only')
    parser.add_argument('--roi', type=float, nargs=6, help='map Xmin Xmax Ymin Ymax, base Zmin Zmax')
    args = parser.parse_args()
    if args.corridor and args.scene != 'empty':
        parser.error('moving corridor restricted to empty scene')
    if not 2 <= args.seconds <= 90 or bool(args.roi) != (args.scene != 'unlabelled'):
        parser.error('2..90 seconds, measured ROI required only for labelled scenes')
    if args.roi:
        box = np.array(args.roi).reshape(3, 2)
        if not np.isfinite(box).all() or (box[:, 0] >= box[:, 1]).any() or box[2, 0] < .05:
            parser.error('invalid bounds or floor included')
    result = collect(args)
    result['issues'] = issues(result)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    # Never declare full dynamic acceptance from a single segment.
    if result['issues']:
        raise SystemExit(1)
