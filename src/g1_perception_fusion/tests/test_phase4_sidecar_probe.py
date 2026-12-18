import math
import struct
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from phase4_sidecar_probe import NS, timing, motion, pose_at, occupancy, issues, decode_livox, moved


class SegmentTest(unittest.TestCase):
    def test_motion_trigger_ignores_jitter_and_wrap(self):
        start = (0, 7., 8., math.pi-.01)
        noisy = (NS, 7.01, 7.99, -math.pi+.01)
        self.assertFalse(moved(start, noisy, False))
        self.assertFalse(moved(start, noisy, True))
        self.assertTrue(moved(start, (NS, 7.07, 8., 0), False))
        self.assertTrue(moved(start, (NS, 7., 8., -math.pi+.08), True))

    def test_livox_wire_and_invalid_counts(self):
        header = struct.pack('<IIII11sQIB3sI', 1, 7, 23, 11, b'livox_frame', 4, 2, 0, b'abc', 2)
        payload = struct.pack('<IfffBBB', 9, 1, 2, 3, 4, 5, 6)
        payload += struct.pack('<IfffBBB', 10, 7, 8, 9, 0, 0, 0)
        k, xyz = decode_livox(header + payload)
        self.assertEqual(k, 7*NS+23)
        np.testing.assert_array_equal(xyz, [[1,2,3], [7,8,9]])
        for bad in (header[:10], header + payload[:-1], header.replace(b'livox', b'other') + payload,
                    header[:-4] + struct.pack('<I', 3) + payload):
            with self.assertRaises(ValueError):
                decode_livox(bad)

    def setUp(self):
        self.depth = list(range(NS, 11*NS, NS//10))
        self.states = dict.fromkeys(self.depth, 'FIT')
        self.clouds = {k: (k + 150_000_000, None) for k in self.depth}
        self.trace = [(k, .25*(k-NS)/NS, 0, 0) for k in self.depth]
        self.trace.append((11*NS, 2.5, 0, 0))

    def metrics(self):
        return timing(NS, 11*NS, self.depth, self.states, self.clouds, [2, 1.5])

    def test_exact_limits_include_final_prior_interval(self):
        self.states.update(dict.fromkeys(self.depth[-5:], 'PRIOR'))
        self.states[self.depth[3]] = 'HELD'
        r = self.metrics()
        self.assertEqual((r['fit_held_pct'], r['longest_prior_s'], r['p95_ms']), (95, .5, 150))
        self.assertTrue(r['timing_ground_memory_ok'])
        self.assertTrue(r['warn_memory'])
        self.states[self.depth[-6]] = 'PRIOR'
        self.assertFalse(self.metrics()['timing_ground_memory_ok'])

    def test_missing_or_future_inputs_never_pass(self):
        del self.states[self.depth[0]]
        del self.clouds[self.depth[1]]
        r = self.metrics()
        self.assertFalse(r['complete'])
        self.assertEqual(r['states']['MISSING'], 1)
        self.assertEqual(r['matched_outputs'], 99)
        self.depth[4] = self.depth[3]
        with self.assertRaises(ValueError):
            self.metrics()

    def test_clock_and_memory(self):
        self.clouds[NS] = (NS-1, None)
        self.assertFalse(self.metrics()['complete'])
        self.clouds[NS] = (NS, None)
        r = timing(NS, 11*NS, self.depth, self.states, self.clouds, [1.49])
        self.assertFalse(r['timing_ground_memory_ok'])
        self.depth = self.depth[5:]
        self.assertFalse(self.metrics()['complete'])

    def test_motion_and_nonmotion(self):
        r = self.metrics()
        r.update(errors={}, scene='unlabelled', segment='straight',
                 **motion(self.trace, NS, 11*NS))
        self.assertAlmostEqual(r['max_speed_500ms_mps'], .25)
        self.assertEqual(issues(r), [])
        r.update(motion([(k, 0, 0, 0) for k, *_ in self.trace], NS, 11*NS))
        self.assertIn('no_clear_translation', issues(r))
        r.update(segment='turn', p95_ms=151, max_speed_500ms_mps=.81)
        self.assertEqual(set(issues(r)), {'no_clear_turn', 'latency', 'speed'})

    def test_yaw_wrap_and_coverage(self):
        samples = [(0, 0, 0, 3.1), (NS//10, 1, 0, -3.1)]
        self.assertAlmostEqual(pose_at(samples, [0, NS//10], NS//20)[2], math.pi)
        with self.assertRaises(ValueError):
            pose_at(samples, [0, NS//10], NS//5)

    def test_scan_pairing_compensates_motion_and_deduplicates(self):
        roi = [.99, 1.01, -.5, .5, .1, .3]
        p = np.array([[1., y, .2] for y in (.01, .11, .21)])
        k = NS + NS//10
        scans = [(k, (p - [.025, 0, 0])[:1])]
        clouds = {NS: (0, p), k+1: (0, np.empty((0, 3)))}
        r = occupancy(scans, clouds, self.trace, roi, 'target')
        self.assertEqual((r['lidar_misses'], r['supplemented_misses'], r['reduction_pct']),
                         (1, 0, 100))
        r = occupancy([(NS, p)], clouds, self.trace, roi, 'target')
        self.assertIsNone(r['reduction_pct'])
        r = occupancy(scans, {NS:(0, p[:2])}, self.trace, roi, 'target')
        self.assertEqual(r['supplemented_misses'], 1)
        r = occupancy(scans, {k+1:(0, p)}, self.trace, roi, 'target')
        self.assertEqual((r['missing_pairs'], r['supplemented_misses']), (1, 1))

    def test_empty_corridor(self):
        p = np.array([[1., y, .2] for y in (.01, .11, .21)])
        r = occupancy([(5*NS, p)], {5*NS:(0, p)}, self.trace,
                      [.6, 1.8, -.4, .4, .1, .3], 'empty', corridor=True)
        self.assertEqual(r['false_positive_scans'], 1)
        self.assertEqual(r['roi_frame'], 'base_link')

    def test_supplement_only_corridor_hit_far_from_map_origin(self):
        k = 5*NS
        trace = [(t, 7., 8., math.pi) for t, *_ in self.trace]
        p = np.array([[1., y, .2] for y in (.01, .11, .21)])
        r = occupancy([(k, np.empty((0, 3)))], {k:(0, p)}, trace,
                      [.6, 1.8, -.4, .4, .1, .3], 'empty', corridor=True)
        self.assertEqual((r['lidar_hits'], r['false_positive_scans']), (0, 1))

    def test_corridor_compensates_translation_and_yaw(self):
        j, k = NS, NS+NS//10
        trace = [(j, 7., 7., math.pi/2), (k, 7., 7.05, math.pi/2+.1),
                 (k+NS//10, 7., 7.1, math.pi/2+.2)]
        p = np.array([[1.05, y, .2] for y in (.01, .11, .21)])
        r = occupancy([(k, np.empty((0, 3)))], {j:(0, p)}, trace,
                      [.99, 1.02, -.10, .12, .1, .3], 'empty', corridor=True)
        self.assertEqual(r['false_positive_scans'], 1)


if __name__ == '__main__':
    unittest.main()
