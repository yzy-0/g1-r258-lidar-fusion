from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import calibrate_mid360_r258_depth as calibration


def header(stamp, frame='livox_frame'):
    return NS(stamp=NS(to_sec=lambda: stamp), frame_id=frame)


def messages(count=20, encoding='16UC1', bigendian=0):
    info = NS(header=header(1), K=[10, 0, 16, 0, 10, 16, 0, 0, 1], width=32, height=32)
    rows = [(calibration.INFO, info, None)]
    point = calibration.CAD_R.T @ (np.array([0, 0, 1]) - calibration.CAD_T)
    for index in range(count):
        stamp = 1 + index * .1
        lidar = NS(header=header(stamp), points=[NS(x=point[0], y=point[1], z=point[2])])
        depth = NS(header=header(stamp, 'camera_link'), width=32, height=32, step=64,
                   encoding=encoding, is_bigendian=bigendian,
                   data=np.full((32, 32), 1000, dtype='<u2').tobytes())
        rows.extend([(calibration.LIDAR, lidar, None), (calibration.DEPTH, depth, None)])
    return rows


class FakeBag:
    rows = []

    def __init__(self, path):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read_messages(self, topics):
        return (row for row in self.rows if row[0] in topics)


class CalibrationTests(unittest.TestCase):
    def load(self, rows, **kwargs):
        FakeBag.rows = rows
        with patch.dict(sys.modules, {'rosbag': NS(Bag=FakeBag)}):
            return calibration.load_frames('fake.bag', 'livox_frame', **kwargs)

    def test_prior_changes_projection(self):
        config = {'extrinsics_R': np.eye(3).ravel().tolist(), 'extrinsics_t': [0, 0, 0]}
        r, t = calibration.read_prior(config)
        rows = messages(1)
        rows[1][1].points = [NS(x=0., y=0., z=1.)]
        self.assertFalse(self.load(rows))
        self.assertEqual(len(self.load(rows, prior_R=r, prior_t=t)), 1)

    def test_invalid_priors(self):
        base = {'extrinsics_R': np.eye(3).ravel().tolist(), 'extrinsics_t': [0, 0, 0]}
        for change in ({'extrinsics_R': np.diag([1., -1., 1.]).ravel().tolist()},
                       {'extrinsics_t': [0, 0, np.nan]}, {'extrinsics_t': [0, 0]}):
            with self.assertRaises(ValueError):
                calibration.read_prior({**base, **change})

    def test_bounded_selection(self):
        frames = self.load(messages(), max_frames=3)
        self.assertEqual(len(frames), 3)
        for points, depth, intrinsics in frames:
            self.assertEqual(points.shape, (1, 3))
            self.assertTrue(np.all(depth == 1))

    def test_malformed_depth_rejected(self):
        for rows in (messages(encoding='32FC1'), messages(bigendian=1)):
            with self.assertRaisesRegex(ValueError, 'malformed'):
                self.load(rows)

    def test_zero_stamp_rejected(self):
        rows = messages()
        rows[0][1].header = header(0)
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            self.load(rows)

    def test_camera_info_change_rejected(self):
        rows = messages(1)
        rows.append((calibration.INFO, NS(header=header(2), width=32, height=32,
                                         K=[11, 0, 16, 0, 10, 16, 0, 0, 1]), None))
        with self.assertRaisesRegex(ValueError, 'changing CameraInfo'):
            self.load(rows)

    def test_holdout_requires_two_distinct_bags(self):
        for paths in [['fake.bag'], ['fake.bag', './fake.bag'], ['a.bag', 'b.bag', './a.bag']]:
            with patch.object(sys, 'argv', ['calibrate', '--bags', *paths, '--holdout-last']):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    calibration.main()
                self.assertEqual(result.exception.code, 2)

    def test_rotation_rejects_reflection(self):
        calibration.validate_rotation(np.eye(3))
        with self.assertRaises(ValueError):
            calibration.validate_rotation(np.diag([1., 1., -1.]))


if __name__ == '__main__':
    unittest.main()
