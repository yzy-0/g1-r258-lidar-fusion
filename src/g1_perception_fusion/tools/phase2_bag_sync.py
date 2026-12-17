#!/usr/bin/env python3
"""Report offline nearest-acquisition timestamp alignment from a ROS1 bag."""

import argparse
from bisect import bisect_left
from decimal import Decimal
import sys

import rosbag

from verify_phase2_phase4_gates import sync_gate, verdict


NS_PER_SECOND = Decimal(1000000000)


def nearest(sorted_stamps, target):
    index = bisect_left(sorted_stamps, target)
    candidates = sorted_stamps[max(0, index - 1):index + 1]
    return min(candidates, key=lambda stamp: abs(stamp - target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag')
    parser.add_argument('rgb')
    parser.add_argument('det')
    parser.add_argument('depth')
    args = parser.parse_args()
    topics = (args.rgb, args.det, args.depth)
    if len(set(topics)) != len(topics):
        parser.error('expected three distinct raw input topics')
    stamps = {topic: [] for topic in topics}
    try:
        with rosbag.Bag(args.bag) as bag:
            for topic, message, _ in bag.read_messages(topics=topics):
                stamp = getattr(getattr(message, 'header', None), 'stamp', None)
                if stamp is None or stamp.to_nsec() <= 0:
                    raise ValueError(f'{topic}: missing or zero acquisition timestamp')
                stamps[topic].append(stamp.to_nsec())
        for topic in topics:
            if not stamps[topic]:
                raise ValueError(f'{topic}: no frames')
            stamps[topic].sort()
        rgb, det, depth = (stamps[topic] for topic in topics)
        pairs = [(stamp, nearest(det, stamp), nearest(depth, stamp)) for stamp in rgb]
        print(f'Offline nearest timestamps for all RGB frames; frames may be reused. '
              f'raw rgb/det/depth={len(rgb)}/{len(det)}/{len(depth)}; '
              f'unique matched det/depth={len({row[1] for row in pairs})}/{len({row[2] for row in pairs})}')
        passed, report = sync_gate(tuple(Decimal(value) / NS_PER_SECOND for value in row) for row in pairs)
    except (OSError, ValueError, rosbag.ROSBagException) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 2
    print('\n'.join(report))
    print(f'RESULT: {verdict(passed)}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
