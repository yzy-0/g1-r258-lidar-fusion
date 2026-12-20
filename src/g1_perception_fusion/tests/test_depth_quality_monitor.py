import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "tools"))
from depth_quality_monitor import diagnose, snapshot, transforms


class TestDepthQuality(unittest.TestCase):
    def setUp(self):
        self.poses = transforms(*(yaml.safe_load(
            (PACKAGE / "config" / ("r258_chest_" + name + ".yaml")).read_text(encoding="utf8"))
            for name in ("extrinsics", "geom")))
        x, y = np.meshgrid(np.linspace(.7, 2.9, 35), np.linspace(-1, 1, 25))
        self.floor = np.column_stack((x.ravel(), y.ravel(), (.011*x - .0017).ravel()))
        r, t = self.poses[0]
        self.scan = (self.floor - t) @ r
        self.k = (140., 140., 80., 60.)
        v, u = np.indices((120, 160))
        rays = np.stack(((u-80)/140, (v-60)/140, np.ones_like(v)), axis=-1)
        r, t = self.poses[1]
        dx, _, dz = (rays @ r.T).transpose(2, 0, 1)
        self.depth = np.where(dz < -.1, (t[2] - .011*t[0] + .0017)/(.011*dx - dz), 0.)
        self.white = np.full((120, 160, 3), 255, np.uint8)

    def check_frame(self, rgb=None):
        result = diagnose(self.depth, self.k, self.scan, self.poses, rgb)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["traversability"], "unknown")
        return result

    def test_matte_floor_with_real_transforms(self):
        result = self.check_frame()
        self.assertFalse(result["degraded"])
        self.assertAlmostEqual(result["lidar"]["tilt_deg"], .63023, places=4)
        self.assertAlmostEqual(result["lidar"]["intercept_m"], -.0017)
        self.assertAlmostEqual(result["ground"]["bias_m"], 0.)
        self.assertEqual(result["ground"]["inlier_ratio"], 1.)

    def test_reflective_floor_range_and_noise(self):
        self.depth[:, :54] = 9.
        result = self.check_frame(self.white)
        self.assertEqual(result["reasons"], ["ground_unverified_left"])
        self.assertEqual(result["zones"]["left"]["valid_ratio"], 0.)
        self.assertEqual(result["rgb"], dict(overexposed=1., low_texture=1.))
        self.depth *= np.where(np.indices(self.depth.shape)[0] % 2, 1.25, .75)
        result = self.check_frame()
        self.assertTrue(result["degraded"])
        self.assertEqual(result["ground"]["inliers"], 0)
        self.assertGreater(result["ground"]["p95_abs_m"], .2)

    def test_missing_or_vertical_lidar(self):
        self.scan[:, 0] = 1.
        for scan in (self.scan, None, np.empty((0, 3))):
            self.scan = scan
            self.assertIn("lidar_reference_invalid", self.check_frame()["reasons"])

    def test_white_low_box_preserved(self):
        self.depth[-8:, 66:94] *= .8
        before = self.depth.copy()
        result = self.check_frame(self.white)
        self.assertEqual(result["ground"], self.check_frame()["ground"])
        self.assertLess(result["zones"]["center"]["ground_inlier_ratio"], 1.)
        np.testing.assert_array_equal(before, self.depth)

    def test_dropout_or_stale_lidar(self):
        self.assertTrue(snapshot({}, self.poses, 10, 10)["degraded"])
        def header(stamp):
            return SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda: stamp), frame_id="livox_frame")
        depth = SimpleNamespace(header=header(9.97), width=160, height=120, step=320,
                                encoding="16UC1", is_bigendian=False,
                                data=(self.depth*1000).astype("<u2").tobytes())
        info = SimpleNamespace(width=160, height=120, K=[140, 0, 80, 0, 140, 60])
        samples = dict(depth=(10, depth), info=(10, info),
                       lidar=(10, SimpleNamespace(header=header(9.6))))
        self.assertIn("lidar_reference_invalid", snapshot(samples, self.poses, 10, 10)["reasons"])
        self.assertIn("depth_missing_or_stale", snapshot(samples, self.poses, 10, 11)["reasons"])
        points = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in self.scan]
        samples["lidar"] = (10, SimpleNamespace(header=header(10), point_num=len(points), points=points))
        self.assertFalse(snapshot(samples, self.poses, 10, 10)["degraded"])
        del samples["depth"]
        partial = snapshot(samples, self.poses, 10, 10)
        self.assertTrue(partial["degraded"])
        self.assertAlmostEqual(partial["lidar"]["intercept_m"], -.0017)


if __name__ == "__main__":
    unittest.main()
