import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from phase4_sidecar_probe import NS, timing, motion, pose_at, occupancy, issues


class SegmentTest(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
