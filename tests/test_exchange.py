"""Adapter controls with synthetic inputs only."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from warpprep import Grid
from warpprep.adapters.itk import serialize_pulls, validate_pulls
from warpprep.runtime.exchange import _validate_ack


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.poses = np.repeat(np.eye(4)[None], 3, axis=0)
        self.poses[1, :3, :3] = Rotation.from_rotvec([.05, -.09, .12]).as_matrix()
        self.poses[2, :3, 3] = [-.1, 5., 7.]

    def test_order(self):
        p = self.poses
        validate_pulls(p, np.arange(3), 3)
        for order in ([1, 0, 2], [0, 1, 1], [0, 2]):
            with self.assertRaises(ValueError):
                validate_pulls(p, order, 3)
        with self.assertRaises(ValueError):
            validate_pulls(p[:2], [0, 1], 3)
        p[2, 2, 2] = -1
        with self.assertRaises(ValueError):
            validate_pulls(p, np.arange(3), 3)

    def test_receipt(self):
        ack = dict(job="test", backend="cuda", device_uuid="chosen", frames=3)
        _validate_ack(ack, "test", 3, "chosen")
        for item in [dict(job="other"), dict(backend="cpu"), dict(device_uuid="other"),
                     dict(frames=2)]:
            with self.assertRaises(ValueError):
                _validate_ack({**ack, **item}, "test", 3, "chosen")

    @unittest.skipUnless(importlib.util.find_spec("nitransforms"), "needs nitransforms")
    def test_oblique(self):
        from nitransforms.io.itk import ITKLinearTransformArray

        grid = Grid((31, 41, 53), self.poses[1] @ np.diag([-2., 2., 2.2, 1.]))
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "motion.npz", Path(tmp) / "series.txt"
            data = dict(pull_ras=self.poses, frame=np.arange(3), center_ras=grid.center,
                        reference0=-1, coordinate_system="RAS_mm")
            np.savez(src, direction="moving_to_reference", **data)
            with self.assertRaises(ValueError):
                serialize_pulls(src, dst, 3, grid)
            self.assertFalse(dst.exists())
            np.savez(src, direction="reference_to_moving", **data)
            self.assertLess(serialize_pulls(src, dst, 3, grid), .01)
            loaded = ITKLinearTransformArray.from_filename(dst).to_ras()
            np.testing.assert_allclose(loaded, self.poses, rtol=0, atol=1e-5)
