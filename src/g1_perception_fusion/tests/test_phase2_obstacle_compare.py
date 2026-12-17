from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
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

    def test_overlapping_voxels_are_not_double_counted(self):
        self.assertEqual(summarize([({1, 2}, {2})], 3)['supplemented_misses'], 1)

    def test_zero_baseline_misses_is_inconclusive(self):
        result = summarize([({1, 2, 3}, set())], 3)
        self.assertIsNone(result['relative_miss_reduction_percent'])
        self.assertFalse(result['target_20_percent_pass'])

    def test_empty_trials(self):
        with self.assertRaises(ValueError):
            summarize([], 3)


if __name__ == '__main__':
    unittest.main()
