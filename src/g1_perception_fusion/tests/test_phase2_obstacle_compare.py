from pathlib import Path
import sys
import io
import json
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import yaml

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

    def test_published_floor_forward_and_independent_camera_calibration(self):
        cfg = yaml.safe_load(compare.DEFAULT_CONFIG.read_text(encoding='utf-8'))
        geom = yaml.safe_load(compare.DEFAULT_CONFIG.with_name('r258_chest_geom.yaml').read_text(encoding='utf-8'))
        r, t = compare.published_pose(cfg)
        c = np.array(geom['optical_to_output_R']).reshape(3, 3)
        u = np.array(geom['optical_to_output_t'])
        for rotation in [r, c]:
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        # Independent normals measured in the empty recording.
        for rotation, offset, normal, height in [
                (r, t, [.17316156, .03673181, .98420823], 1.22954),
                (c, u, [-.04397304, -.9972215, -.06013025], 1.00772)]:
            np.testing.assert_allclose(rotation @ normal, [0, 0, 1], atol=.005)
            self.assertLess(abs((rotation @ (-height * np.array(normal)) + offset)[2]), .005)
        np.testing.assert_allclose(t[:2], [0., 0.])
        np.testing.assert_allclose(u[:2], [.102, 0.])
        self.assertAlmostEqual(r[1, 0], 0.)
        self.assertAlmostEqual(c[1, 2], 0.)
        self.assertGreater(r[1, 1], 0.)
        self.assertGreater(c[0, 2], 0.)
        # TASK-029.2: the R258 mount was physically re-fixed at 10.02 deg down
        # (z=0.9721 m, roll=-1.82 deg).  Its directly measured camera prior no
        # longer equals optical_to_output^-1 * lidar_to_output (the latter was
        # intentionally left unchanged); do not force the old algebraic closure.
        # The camera prior is still required to be an independent valid SE(3).
        camera_R = np.asarray(cfg['extrinsics_R'], dtype=float).reshape(3, 3)
        camera_t = np.asarray(cfg['extrinsics_t'], dtype=float)
        np.testing.assert_allclose(camera_R.T @ camera_R, np.eye(3), atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(camera_R), 1.0, places=8)
        self.assertEqual(camera_t.shape, (3,))
        self.assertTrue(np.isfinite(camera_t).all())

    def test_duplicate_flip_and_bad_rotation_rejected(self):
        cfg = yaml.safe_load(compare.DEFAULT_CONFIG.read_text(encoding='utf-8'))
        for override in [{'output_invert_lidar_yz': True},
                         {'lidar_to_output_R': np.diag([1., -1., -1.])},
                         {'lidar_to_output_R': np.diag([1., -1., 1.])}]:
            with self.assertRaises(ValueError):
                compare.published_pose({**cfg, **override})

    def test_empty_trials(self):
        with self.assertRaises(ValueError):
            summarize([], 3)


if __name__ == '__main__':
    unittest.main()
