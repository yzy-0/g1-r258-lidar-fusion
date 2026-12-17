#!/usr/bin/env python3
"""Offline PASS/FAIL gates for matched frames, depth accuracy, and thermal stability."""

import argparse
import csv
import io
import json
import sys
import unittest
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median


OFFSET_M = Decimal('0.00251')
THERMAL_SECONDS = 1800


def read_rows(stream, suffix, fields):
    if suffix == '.csv':
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not set(fields).issubset(headers):
            raise ValueError('CSV requires unique headers including ' + ', '.join(fields))
        records = ((reader.line_num, row) for row in reader)
    elif suffix == '.jsonl':
        records = ((number, line) for number, line in enumerate(stream, 1) if line.strip())
    else:
        raise ValueError('expected a .csv or .jsonl file')
    count = 0
    for number, record in records:
        try:
            row = json.loads(record, parse_float=Decimal) if suffix == '.jsonl' else record
            if not isinstance(row, dict) or None in row:
                raise ValueError('expected one record with named fields')
            values = tuple(Decimal(str(row[field])) for field in fields)
            if not all(value.is_finite() for value in values):
                raise ValueError('expected finite numbers')
        except (KeyError, InvalidOperation, ValueError) as exc:
            raise ValueError('line {}: invalid {} ({})'.format(number, ', '.join(fields), exc)) from exc
        count += 1
        yield values
    if not count:
        raise ValueError('no data rows')


def p95(values):
    """Linearly interpolate at zero-based rank 0.95 * (n - 1)."""
    ordered = sorted(values)
    rank, remainder = divmod(95 * (len(ordered) - 1), 100)
    if not remainder:
        return ordered[rank]
    return ordered[rank] + (ordered[rank + 1] - ordered[rank]) * Decimal(remainder) / 100


def verdict(passed):
    return 'PASS' if passed else 'FAIL'


def sync_gate(rows):
    det_ms, dep_ms = [], []
    for rgb, det, dep in rows:
        det_ms.append((det - rgb) * 1000)
        dep_ms.append((dep - rgb) * 1000)
    report = ['Phase 2 sync: n={}, P95=linear, dt=t_stream-t_rgb'.format(len(det_ms))]
    passed = True
    for name, values, limit in [('dt_det', det_ms, 50), ('dt_dep', dep_ms, 120)]:
        absolute = [abs(value) for value in values]
        abs_p95 = p95(absolute)
        ok = abs_p95 <= limit
        passed &= ok
        report.append('{} {}: signed median={:.6f}, P95={:.6f}, max={:.6f}; '
                      'abs median={:.6f}, P95={:.6f}, max={:.6f} ms (abs P95 <= {} ms)'.format(
                          verdict(ok), name, median(values), p95(values), max(values),
                          median(absolute), abs_p95, max(absolute), limit))
    return passed, report


def depth_gate(rows, subtract_offset):
    offset = OFFSET_M if subtract_offset else Decimal(0)
    groups = defaultdict(list)
    for reference, measured in rows:
        if not Decimal('0.4') <= reference <= 5:
            raise ValueError('z_ref_m outside the supplied curve range [0.4, 5.0] m')
        if measured <= offset:
            raise ValueError('depth_m must be positive after the selected correction')
        groups[reference].append((measured - offset - reference) * 1000)
    report = ['Phase 1/2 depth: subtract {:.2f} mm; limit=4.5 * Z^2 mm; gate per reference Z'.format(
        offset * 1000)]
    total = Decimal(0)
    count = 0
    passed = True
    for reference, errors in sorted(groups.items()):
        squares = sum(error**2 for error in errors)
        mean_square = squares / len(errors)
        limit = Decimal('4.5') * reference**2
        ok = mean_square <= limit**2
        passed &= ok
        report.append('{} Z={} m n={}: RMSE={:.6f} mm (limit={:.6f} mm)'.format(
            verdict(ok), reference, len(errors), mean_square.sqrt(), limit))
        total += squares
        count += len(errors)
    report.append('Pooled RMSE={:.6f} mm (informational; n={})'.format((total / count).sqrt(), count))
    return passed, report


def observed_fps(stamps):
    return Decimal(len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else Decimal(0)


def thermal_gate(rows, window_s, max_mean_mm, max_drift_mm, min_fps, max_gap_s):
    stamps, depths = [], []
    for stamp, depth in rows:
        if depth <= 0 or (stamps and stamp <= stamps[-1]):
            raise ValueError('thermal requires positive depth and strictly increasing timestamps')
        stamps.append(stamp)
        depths.append(depth)
    duration = stamps[-1] - stamps[0]
    report = ['Phase 4 thermal: n={}, duration={:.6f} s (required >= {} s), window={} s'.format(
        len(stamps), duration, THERMAL_SECONDS, window_s)]
    if duration < THERMAL_SECONDS:
        return False, report + ['FAIL insufficient duration']
    first_count = sum(stamp < stamps[0] + window_s for stamp in stamps)
    last_count = sum(stamp > stamps[-1] - window_s for stamp in stamps)
    first_mean = sum(depths[:first_count]) / first_count
    last_mean = sum(depths[-last_count:]) / last_count
    drift = (last_mean - first_mean) * 1000
    max_drift = max(abs(depth - first_mean) for depth in depths) * 1000
    gaps = [right - left for left, right in zip(stamps, stamps[1:])]
    fps = [observed_fps(series) for series in (stamps, stamps[:first_count], stamps[-last_count:])]
    report.append('first mean={:.6f} m (n={}), last mean={:.6f} m (n={}); '
                  'fps overall/first/last={:.6f}/{:.6f}/{:.6f}, gap P95={:.6f} s'.format(
                      first_mean, first_count, last_mean, last_count, *fps, p95(gaps)))
    checks = [
        ('abs(last mean - first mean) mm', abs(drift), '<=', max_mean_mm),
        ('max abs(depth - first mean) mm', max_drift, '<=', max_drift_mm),
        ('min(overall, first, last) fps', min(fps), '>=', min_fps),
        ('max inter-frame gap s', max(gaps), '<=', max_gap_s),
    ]
    report.append('signed last-minus-first drift={:.6f} mm'.format(drift))
    passed = True
    for label, value, relation, limit in checks:
        ok = value <= limit if relation == '<=' else value >= limit
        passed &= ok
        report.append('{} {}={:.6f} (required {} {})'.format(verdict(ok), label, value, relation, limit))
    return passed, report


def self_test():
    class GateTests(unittest.TestCase):
        def test_sync_boundaries_and_signed_offsets(self):
            fields = ('t_rgb_s', 't_det_s', 't_dep_s')
            log = io.StringIO(','.join(fields) + '\n1700000000.000000001,1699999999.950000001,1700000000.120000001\n')
            passed, report = sync_gate(read_rows(log, '.csv', fields))
            self.assertTrue(passed)
            self.assertIn('signed median=-50.000000', report[1])
            log = io.StringIO('{"t_rgb_s":1,"t_det_s":0.949,"t_dep_s":1.121}\n')
            passed, report = sync_gate(read_rows(log, '.jsonl', fields))
            self.assertFalse(passed)
            self.assertTrue(all(line.startswith('FAIL') for line in report[1:]))

        def test_percentile_interpolation(self):
            self.assertEqual(p95([Decimal(0), Decimal(100)]), Decimal(95))

        def test_depth_curve_and_offset(self):
            points = [('0.4', '0.72'), ('0.8', '2.88'), ('1.2', '6.48'), ('1.6', '11.52'),
                      ('2.0', '18.00'), ('2.4', '25.92'), ('3.2', '46.08'), ('4.0', '72.00'), ('5.0', '112.50')]
            rows = [(Decimal(z_ref), Decimal(z_ref) + Decimal(limit) / 1000 + OFFSET_M)
                    for z_ref, limit in points]
            self.assertTrue(depth_gate(rows, True)[0])
            self.assertFalse(depth_gate(rows, False)[0])
            mixed = [(Decimal(2), Decimal(2))] * 100 + [(Decimal('0.4'), Decimal('0.401'))]
            self.assertFalse(depth_gate(mixed, False)[0])

        def test_thermal_boundaries_and_interruption(self):
            rows = [(Decimal(index), Decimal('1.001') if index > 1740 else Decimal(1))
                    for index in range(1801)]
            limits = (60, 1, 1, 1, 1)
            self.assertTrue(thermal_gate(rows, *limits)[0])
            self.assertFalse(thermal_gate(rows[:-1], *limits)[0])
            self.assertFalse(thermal_gate(rows, 60, 0, 1, 1, 1)[0])
            self.assertFalse(thermal_gate(rows, 60, 1, 1, 2, 1)[0])
            self.assertFalse(thermal_gate(rows[:900] + rows[901:], 60, 1, 1, Decimal('0.99'), 1)[0])
            self.assertFalse(thermal_gate(rows[:900] + [(Decimal(900), Decimal('1.002'))]
                                          + rows[901:], *limits)[0])
            with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                thermal_gate(rows[:2] + rows[1:], *limits)

        def test_bad_input(self):
            for suffix, data in [('.csv', 'depth_m\n'), ('.csv', 'depth_m\n1,2\n'),
                                 ('.jsonl', '{"depth_m":NaN}\n'), ('.jsonl', '{}\n')]:
                with self.subTest(data=data), self.assertRaises(ValueError):
                    list(read_rows(io.StringIO(data), suffix, ('depth_m',)))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GateTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def threshold(text):
    try:
        value = Decimal(text)
        if value.is_finite() and value >= 0:
            return value
    except InvalidOperation:
        pass
    raise argparse.ArgumentTypeError('expected a non-negative finite number')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', help='run built-in tests without files')
    commands = parser.add_subparsers(dest='command')
    sync = commands.add_parser('sync', help='Phase 2 matched-frame soft sync')
    sync.add_argument('log', type=Path, help='CSV/JSONL: t_rgb_s,t_det_s,t_dep_s (same clock, seconds)')
    depth = commands.add_parser('depth', help='Phase 1/2 tape-measured optical axis depth accuracy')
    depth.add_argument('log', type=Path, help='CSV/JSONL: z_ref_m,depth_m (meters)')
    depth.add_argument('--subtract-origin-offset', action='store_true', help='subtract 2.51 mm from raw depth')
    thermal = commands.add_parser('thermal', help='Phase 4 continuous fixed-target depth stability')
    thermal.add_argument('log', type=Path, help='CSV/JSONL: t_s,depth_m (one sample per depth frame)')
    thermal.add_argument('--window-s', type=threshold, default=Decimal(60), help='edge window, default 60 s')
    thermal.add_argument('--max-mean-drift-mm', type=threshold, required=True)
    thermal.add_argument('--max-drift-mm', type=threshold, required=True)
    thermal.add_argument('--min-fps', type=threshold, required=True)
    thermal.add_argument('--max-gap-s', type=threshold, required=True)
    args = parser.parse_args(argv)
    if args.self_test and args.command is None:
        return 0 if self_test() else 1
    if args.self_test or args.command is None:
        parser.error('choose --self-test or one of sync, depth, thermal')
    if args.command == 'thermal':
        if not 0 < args.window_s <= 900 or args.min_fps <= 0 or args.max_gap_s <= 0:
            parser.error('thermal requires 0 < window-s <= 900, min-fps > 0, and max-gap-s > 0')
    try:
        with args.log.open(encoding='utf-8-sig', newline='') as stream:
            suffix = args.log.suffix.lower()
            if args.command == 'sync':
                result = sync_gate(read_rows(stream, suffix, ('t_rgb_s', 't_det_s', 't_dep_s')))
            elif args.command == 'depth':
                result = depth_gate(read_rows(stream, suffix, ('z_ref_m', 'depth_m')), args.subtract_origin_offset)
            else:
                result = thermal_gate(read_rows(stream, suffix, ('t_s', 'depth_m')), args.window_s,
                                      args.max_mean_drift_mm, args.max_drift_mm, args.min_fps, args.max_gap_s)
    except (OSError, ValueError, csv.Error, ArithmeticError) as exc:
        print('FAIL input {}: {}'.format(args.log, exc), file=sys.stderr)
        return 2
    passed, report = result
    print('\n'.join(report))
    print('RESULT: {}'.format(verdict(passed)))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
