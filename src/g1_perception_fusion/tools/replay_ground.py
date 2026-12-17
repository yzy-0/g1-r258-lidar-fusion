"""Run the four fixed acceptance regions on ROS1 bags, cold-starting each core."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import rosbag
import yaml
from phase2_obstacle_compare import DEFAULT_CONFIG, LIDAR, published_pose, stamp_ns, voxel_keys

DEPTH = '/camera/aligned_depth_to_color/image_raw'
INFO = '/camera/color/camera_info'
CHAIR = [1.95, 2.95, -.35, .15, .1, .3]
BOX = [2.30, 3.25, -.95, -.25, .1, .3]
SIDE = [2.30, 3., .10, .60, .1, .30]


def replay(executable, path, bounds):
    rotation, translation = published_pose(yaml.safe_load(DEFAULT_CONFIG.read_text()))
    c = yaml.safe_load(DEFAULT_CONFIG.with_name('r258_chest_geom.yaml').read_text())
    if not c['apply_output_transform'] or not c['adaptive_ground'] or c['confirm_frames'] != 2:
        raise ValueError('expected the adaptive chest configuration')
    scans, clouds, elapsed, modes, counts = [], [], [], Counter(), []
    side_hits = 0
    with rosbag.Bag(path) as bag, subprocess.Popen(
            [executable], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        child.stdin.write(struct.pack('<14d', *c['optical_to_output_R'], *c['optical_to_output_t'],
                                      c['min_output_height_m'], c['depth_max_age_ms']))
        k = next(bag.read_messages(topics=[INFO]))[1].K
        for topic, msg, _ in bag.read_messages(topics=[INFO, DEPTH, LIDAR]):
            if topic == INFO:
                if k != msg.K or (msg.width, msg.height) != (1280, 720):
                    raise ValueError('unexpected camera info')
                continue
            stamp = stamp_ns(msg)
            if topic == LIDAR:
                if msg.header.frame_id != 'livox_frame':
                    raise ValueError('unexpected lidar frame')
                p = np.array([(v.x, v.y, v.z) for v in msg.points]).reshape(-1, 3)
                scans.append((stamp, voxel_keys(p @ rotation.T + translation, bounds, .05)))
                continue
            if ((msg.width, msg.height, msg.step, msg.is_bigendian) != (1280, 720, 2560, 0)
                    or msg.encoding not in ('16UC1', 'mono16') or len(msg.data) != 1280*720*2):
                raise ValueError('invalid depth format')
            child.stdin.write(struct.pack('<5d', msg.header.stamp.to_sec(), k[0], k[4], k[2], k[5]))
            child.stdin.write(msg.data)
            child.stdin.flush()
            ms, mode, count = struct.unpack('<dII', child.stdout.read(16))
            p = np.frombuffer(child.stdout.read(12*count), '<f4').reshape(count, 3)
            if not clouds:
                if count:
                    raise ValueError('warm-up frame bypassed confirmation')
                clouds.append((stamp, set()))
                continue
            elapsed.append(ms)
            counts.append(count)
            modes[['disabled', 'fit', 'held', 'prior'][mode]] += 1
            side_hits += int(len(voxel_keys(p, SIDE, .05)) >= 3)
            clouds.append((stamp, voxel_keys(p, bounds, .05)))
        child.stdin.close()
        if child.wait():
            raise RuntimeError('replay core failed')
    times = [stamp for stamp, _ in clouds]
    if len(times) != 297 or len(scans) != 198 or times != sorted(set(times)):
        raise ValueError('incomplete recording or unordered depth')
    # Trial clock begins with the second depth observation, including unmatched scans.
    scans = [(stamp, keys) for stamp, keys in scans if stamp >= times[1]]
    hits = missing = 0
    for stamp, lidar in scans:
        j = bisect_right(times, stamp) - 1
        geom = set()
        if j >= 0 and stamp-times[j] <= 120000000:
            geom = clouds[j][1]
        else:
            missing += 1
        hits += int(len(lidar | geom) >= 3)
    return dict(frames=len(elapsed), trials=len(scans), geom=sum(len(g) >= 3 for _, g in clouds[1:]), side=side_hits,
                lidar=sum(len(l) >= 3 for _, l in scans), combined=hits, missing=missing,
                empty=counts.count(0), capped=counts.count(2000), modes=modes,
                ms=np.percentile(elapsed, [50, 95, 100]).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('core')
    parser.add_argument('bags', nargs=4, help='chair, chair control, box, box control')
    args = parser.parse_args()
    if len(set(Path(p).resolve() for p in args.bags)) != 4:
        parser.error('four distinct recordings required')
    rows = []
    for name, path, bounds in zip(['chair', 'clear1', 'box', 'clear2'], args.bags,
                                  [CHAIR, CHAIR, BOX, BOX]):
        result = replay(args.core, path, bounds)
        rows.append(result)
        print(name, json.dumps(result), flush=True)
    passed = (rows[0]['combined'] == rows[0]['trials'] and rows[1]['combined'] == 0
              and rows[2]['geom'] == 296 and rows[3]['geom'] == rows[3]['side'] == 0
              and rows[1]['missing'] == 0
              and all(r['frames'] == 296 and r['trials'] in (197, 198) and r['ms'][1] <= 15 and r['empty'] == 0 and r['modes']['fit'] > 0 for r in rows))
    raise SystemExit(0 if passed else 1)
