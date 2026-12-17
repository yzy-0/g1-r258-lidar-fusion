from pathlib import Path
import sys
import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import phase2_obstacle_compare as compare
from phase2_obstacle_compare import summarize, voxel_keys


class ObstacleCompareTests(unittest.TestCase):
    def test_voxels_exclude_floor_nonfinite_and_background(self):
        keys = voxel_keys([[1, 0, .1], [1.001, 0, .1], [1, 0, 0], [4, 0, .1],
                           [float('nan'), 0, .1]], [.5, 1.5, -.5, .5, .05, .3], .05)
        self.assertEqual(len(keys), 1)

    def test_missing_geom_remains_miss(self):
        result = summarize([(set(), set()), ({1}, {2, 3})], 3)
        self.assertEqual(result['lidar_misses'], 2)
        self.assertEqual(result['supplemented_misses'], 1)
        self.assertEqual(result['relative_miss_reduction_percent'], 50)
        self.assertTrue(result['raw_reduction_ge_20_percent'])
        self.assertFalse(result['target_20_percent_pass'])

    def test_overlapping_voxels_are_not_double_counted(self):
        self.assertEqual(summarize([({1, 2}, {2})], 3)['supplemented_misses'], 1)

    def test_zero_baseline_misses_is_inconclusive(self):
        result = summarize([({1, 2, 3}, set())], 3)
        self.assertIsNone(result['relative_miss_reduction_percent'])
        self.assertFalse(result['target_20_percent_pass'])

    def test_saturated_empty_control_invalidates_apparent_gain(self):
        hits = [(set(), {1, 2, 3})] * 3
        report = summarize(hits, 3, control=hits)
        self.assertEqual(report['relative_miss_reduction_percent'], 100)
        self.assertEqual(report['control_supplemented_hits'], 3)
        self.assertFalse(report['target_20_percent_pass'])

    def test_clear_control_and_missing_geometry(self):
        report = summarize([(set(), {1, 2, 3})], 3, control=[(set(), set()), (set(), {1})])
        self.assertEqual(report['control_lidar_hits'], 0)
        self.assertEqual(report['control_supplemented_hits'], 0)
        self.assertTrue(report['target_20_percent_pass'])
        with self.assertRaises(ValueError):
            summarize([(set(), {1, 2, 3})], 3, control=[])

    def test_cli_reports_frame_and_incomplete_control(self):
        argv = ['compare', __file__, '--empty-bag', compare.__file__,
                '--roi', '1', '2', '0', '1', '.1', '.3']
        data = [([(set(), {1, 2, 3})], 0, 0), ([(set(), set()), (set(), set())], 1, 0)]
        out = io.StringIO()
        with patch.dict(sys.modules, {'rosbag': SimpleNamespace()}), patch.object(sys, 'argv', argv):
            with patch.object(compare, 'read_trials', side_effect=data), redirect_stdout(out):
                self.assertEqual(compare.main(), 1)
        report = json.loads(out.getvalue())
        self.assertEqual(report['frame'], 'base_link')
        self.assertTrue(report['raw_reduction_ge_20_percent'])
        self.assertFalse(report['target_20_percent_pass'])

    def test_empty_trials(self):
        with self.assertRaises(ValueError):
            summarize([], 3)


if __name__ == '__main__':
    unittest.main()
