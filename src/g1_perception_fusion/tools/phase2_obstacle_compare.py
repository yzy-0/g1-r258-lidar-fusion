#!/usr/bin/env python3
"""Compare static target occupancy in MID-360 and recorded geometry supplements.

The independently measured target AABB is in the configured output frame.
Each LiDAR scan is a trial. Only preceding geometry acquisition timestamps
within max-age-ms are eligible. Missing geometry remains in the denominator.
This measures geometric observations, without claiming navigation performance.
"""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys

import numpy as np
import yaml

LIDAR = '/livox/lidar'
GEOM = '/g1_r258_fusion_test/sparse_geom/points'
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config/r258_chest_extrinsics.yaml'


def voxel_keys(points, bounds, voxel_m):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    bounds = np.asarray(bounds, dtype=float).reshape(3, 2)
    mask = (np.isfinite(points).all(axis=1) & (points >= bounds[:, 0]).all(axis=1)
            & (points <= bounds[:, 1]).all(axis=1))
    return {tuple(row) for row in np.floor(points[mask] / voxel_m).astype(np.int64)}


def summarize(trials, min_voxels, control=None):
    if not trials:
        raise ValueError('no LiDAR trials')
    baseline_misses = sum(len(lidar) < min_voxels for lidar, geom in trials)
    fused_misses = sum(len(lidar | geom) < min_voxels for lidar, geom in trials)
    reduction = ((baseline_misses - fused_misses) / baseline_misses
                 if baseline_misses else None)
    result = {
        'lidar_trials': len(trials),
        'lidar_misses': baseline_misses,
        'supplemented_misses': fused_misses,
        'lidar_miss_percent': 100.0 * baseline_misses / len(trials),
        'supplemented_miss_percent': 100.0 * fused_misses / len(trials),
        'relative_miss_reduction_percent': None if reduction is None else 100.0 * reduction,
        'raw_reduction_ge_20_percent': reduction is not None and reduction >= 0.20,
        'target_20_percent_pass': False,
    }
    if control is not None:
        if not control:
            raise ValueError('no empty-control LiDAR trials')
        lidar_hits = sum(len(lidar) >= min_voxels for lidar, _ in control)
        combined_hits = sum(len(lidar | geom) >= min_voxels for lidar, geom in control)
        # A hit in the supposedly clear target volume confounds attribution.
        result.update(control_trials=len(control), control_lidar_hits=lidar_hits,
                      control_supplemented_hits=combined_hits,
                      target_20_percent_pass=result['raw_reduction_ge_20_percent'] and combined_hits == 0)
    return result


def stamp_ns(message):
    stamp = message.header.stamp.to_nsec()
    if stamp <= 0:
        raise ValueError('missing or zero acquisition timestamp')
    return stamp


def published_pose(config):
    if 'output_invert_lidar_yz' in config or 'output_z_offset_m' in config:
        raise ValueError('legacy output flip/offset cannot be used with driver-corrected data')
    r = np.asarray(config['lidar_to_output_R'], dtype=float).reshape(3, 3)
    t = np.asarray(config['lidar_to_output_t'], dtype=float)
    if (t.shape != (3,) or not np.isfinite(t).all() or not np.isfinite(r).all()
            or r[0, 0] <= 0 or r[2, 2] <= 0 or not 0.99 < np.linalg.det(r) < 1.01
            or np.max(np.abs(r.T @ r - np.eye(3))) > .01):
        raise ValueError('expected an upright, forward MID-360 rigid transform')
    return r, t


def read_trials(path, config, bounds, args):
    import rosbag
    from sensor_msgs import point_cloud2

    lidar_topic = config.get('lidar_topic', LIDAR)
    lidar_frame = config['lidar_frame_id']
    output_frame = config['output_frame_id']
    rotation, translation = published_pose(config)
    lidar_rows, geom_rows = [], []
    with rosbag.Bag(path) as bag:
        for topic, msg, _ in bag.read_messages(topics=[lidar_topic, args.geom_topic]):
            stamp = stamp_ns(msg)
            if topic == lidar_topic:
                if msg.header.frame_id != lidar_frame:
                    raise ValueError('unexpected LiDAR frame ' + msg.header.frame_id)
                points = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=float).reshape(-1, 3)
                points = points @ rotation.T + translation
                lidar_rows.append((stamp, voxel_keys(points, bounds, args.voxel_m)))
            else:
                if msg.header.frame_id != output_frame:
                    raise ValueError('unexpected geometry frame ' + msg.header.frame_id)
                points = list(point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True))
                geom_rows.append((stamp, voxel_keys(points, bounds, args.voxel_m)))
    if not geom_rows:
        raise ValueError('no geometry messages in bag')
    geom_rows.sort(key=lambda row: row[0])
    geom_stamps = [row[0] for row in geom_rows]
    trials, used_stamps = [], []
    missing = 0
    for stamp, lidar in sorted(lidar_rows):
        index = bisect_right(geom_stamps, stamp) - 1
        if index >= 0 and stamp - geom_stamps[index] <= args.max_age_ms * 1000000:
            geom = geom_rows[index][1]
            used_stamps.append(geom_stamps[index])
        else:
            missing += 1
            geom = set()
        trials.append((lidar, geom))
    if not used_stamps:
        raise ValueError(f'{path}: no synchronized geometry trials')
    return trials, missing, len(used_stamps) - len(set(used_stamps))


def main():
    import rosbag

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag')
    parser.add_argument('--empty-bag', help='Same pose, target removed. Without a clear control, '
                                            'report the raw reduction only (exit 1).')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--roi', type=float, nargs=6, required=True,
                        metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'))
    parser.add_argument('--voxel-m', type=float, default=0.05)
    parser.add_argument('--min-voxels', type=int, default=3)
    parser.add_argument('--max-age-ms', type=float, default=120.0)
    parser.add_argument('--geom-topic', default=GEOM)
    args = parser.parse_args()
    bounds = np.asarray(args.roi).reshape(3, 2)
    if (not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any()
            or not np.isfinite(args.voxel_m) or args.voxel_m <= 0 or args.min_voxels < 1
            or not np.isfinite(args.max_age_ms) or args.max_age_ms < 0):
        parser.error('finite increasing ROI bounds and positive voxel/min-voxels required')
    if bounds[2, 0] < 0.05:
        parser.error('exclude the floor with ROI ZMIN >= 0.05 m')
    try:
        config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if not isinstance(config, dict):
            raise ValueError('expected a lidar configuration mapping')
        trials, missing, reused = read_trials(args.bag, config, bounds, args)
        control = None
        if args.empty_bag:
            if Path(args.bag).samefile(args.empty_bag):
                raise ValueError('empty control must be a separate recording')
            control, control_missing, control_reused = read_trials(args.empty_bag, config, bounds, args)
        report = summarize(trials, args.min_voxels, control)
        if control is not None:
            if control_missing:
                report['target_20_percent_pass'] = False
            report.update(empty_bag=str(Path(args.empty_bag).resolve()),
                          control_missing_geom_trials=control_missing, control_geom_reused_trials=control_reused)
        report.update({
            'bag': str(Path(args.bag).resolve()), 'roi_xyz_min_max_m': args.roi,
            'frame': config['output_frame_id'], 'voxel_m': args.voxel_m, 'min_voxels': args.min_voxels,
            'max_preceding_geom_age_ms': args.max_age_ms,
            'missing_geom_trials': missing,
            'geom_reused_trials': reused,
            'metric': 'static_target_geometric_observation_miss_rate',
            'limitation': 'CAD output transform and measured ROI uncertainty affect occupancy. '
                          'Offline acquisition matching does not measure runtime latency or navigation safety. '
                          'Adjacent trials are correlated. Verify that the control covers the same empty volume.',
        })
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if report['target_20_percent_pass'] else 1
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError, rosbag.ROSBagException) as exc:
        print(f'FAIL {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
