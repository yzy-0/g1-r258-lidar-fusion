#!/usr/bin/env python3
"""Report offline nearest-acquisition timestamp alignment from a ROS1 bag."""

import argparse
from bisect import bisect_left
from decimal import Decimal
import sys

from verify_phase2_phase4_gates import sync_gate, verdict


NS_PER_SECOND = Decimal(1000000000)


def nearest(sorted_stamps, target):
    index = bisect_left(sorted_stamps, target)
    candidates = sorted_stamps[max(0, index - 1):index + 1]
    return min(candidates, key=lambda stamp: abs(stamp - target))


def matching_stats(reference, source, tolerance_ns):
    """Coverage uses every RGB frame. Reuse uses accepted timestamp matches.

    A repeated acquisition timestamp counts as the same source frame, including
    when a bag contains duplicate messages. Matching is offline and may choose
    a future frame. This measures timestamp alignment, not processing latency.
    """
    if not reference or not source or tolerance_ns < 0:
        raise ValueError('nonempty timestamps and nonnegative tolerance required')
    source = sorted(source)
    matches = [nearest(source, stamp) for stamp in reference]
    accepted = [match for stamp, match in zip(reference, matches)
                if abs(match - stamp) <= tolerance_ns]
    unique = len(set(accepted))
    return {
        'reference_frames': len(reference),
        'source_frames': len(source),
        'source_duplicate_timestamps': len(source) - len(set(source)),
        'within_tolerance': len(accepted),
        'coverage_percent': 100.0 * len(accepted) / len(reference),
        'unique_accepted_source_timestamps': unique,
        'reused_matches': len(accepted) - unique,
        'reuse_percent': (100.0 * (len(accepted) - unique) / len(accepted)
                          if accepted else None),
    }


def main():
    import rosbag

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
        for name, source, tolerance in [('det', det, 50000000), ('depth', depth, 120000000)]:
            stats = matching_stats(rgb, source, tolerance)
            reuse = stats['reuse_percent']
            reuse_text = 'undefined' if reuse is None else f'{reuse:.6f}%'
            print(f'{name} tolerance_ms={tolerance / 1000000:g} '
                  f'coverage={stats["within_tolerance"]}/{len(rgb)} '
                  f'({stats["coverage_percent"]:.6f}%) '
                  f'reuse={stats["reused_matches"]}/{stats["within_tolerance"]} '
                  f'({reuse_text}) source_duplicate_timestamps={stats["source_duplicate_timestamps"]}')
        joint = sum(abs(row[1] - row[0]) <= 50000000 and
                    abs(row[2] - row[0]) <= 120000000 for row in pairs)
        print(f'joint_coverage={joint}/{len(rgb)} ({100.0 * joint / len(rgb):.6f}%)')
        print('Coverage denominator is all RGB frames. Reuse denominator is matches '
              'within tolerance; repeated source timestamps count as one frame. '
              'Offline matching can use future frames and does not measure runtime latency.')
        passed, report = sync_gate(tuple(Decimal(value) / NS_PER_SECOND for value in row) for row in pairs)
    except (OSError, ValueError, rosbag.ROSBagException) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 2
    print('\n'.join(report))
    print(f'RESULT: {verdict(passed)}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
