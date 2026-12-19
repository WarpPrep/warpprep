"""All fixtures are synthesized in temporary directories."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import nibabel as nib
import numpy as np

from warpprep import Grid, MotionSeries, SamplingPlan
from warpprep.api import register
from warpprep.io.nifti import FrameSource
from warpprep.ops.motion import estimate_motion
from warpprep.runtime import Runtime


def fixture():
    z, y, x = np.mgrid[:31, :32, :36]
    ref = np.exp(-((x-12)**2/64 + (y-20)**2/110 + (z-13)**2/48))
    ref += 0.6*np.exp(-((x-27)**2/32 + (y-10)**2/32 + (z-17)**2/54))
    data = np.stack([np.roll(ref, i % 3 - 1, axis=2) for i in range(11)]).astype('f4')
    data[8] = ref
    return data, np.diag([-2., 2.5, 3., 1.])


class TestGrid(unittest.TestCase):
    def test_scaled_integer_decoder(self):
        rng = np.random.default_rng(739)
        raw = rng.integers(-32000, 32000, size=(22, 19, 18, 2), dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            for slope in (0.0123, -0.017):
                for reference in (True, False):
                    samples = raw[..., 0] if reference else raw
                    path = Path(tmp) / ("ref.nii.gz" if reference else "source.nii")
                    img = nib.Nifti1Image(samples, self.aff)
                    img.header.set_slope_inter(slope, 301.25)
                    nib.save(img, path)
                    src = FrameSource.open(path, reference=reference)
                    expected = samples.astype(np.float32) * np.float32(slope) + np.float32(301.25)
                    np.testing.assert_array_equal(src.data, expected.T)
                    self.assertTrue(src.data.flags.c_contiguous)
                    np.testing.assert_array_equal(nib.load(path).dataobj.get_unscaled(), samples)

    def test_scale_is_float64_percentile(self):
        rng = np.random.default_rng(713)
        ref = rng.uniform(0., 1000., self.data.shape[1:]).astype(np.float32)
        plan = SamplingPlan.prepare(self.grid, ref)
        xyz = tuple(slice(k, None, 2) for k in plan.phase_xyz)
        expected = np.percentile(ref.T[xyz].astype(np.float64), 99.5)
        self.assertEqual(plan.scale, float(expected))

    def setUp(self):
        self.data, self.aff = fixture()
        self.grid = Grid(self.data.shape[:0:-1], self.aff)

    def test_flip(self):
        a = SamplingPlan.prepare(self.grid, self.data[8])
        transform = np.eye(4)
        transform[0, 0] = -1
        transform[0, 3] = self.grid.shape[0] - 1
        b = SamplingPlan.prepare(Grid(self.grid.shape, self.aff @ transform), self.data[8, :, :, ::-1])
        self.assertEqual(a.phase_xyz, (0, 0, 0))
        self.assertEqual(b.phase_xyz, (1, 0, 0))
        self.assertEqual(a.scale, b.scale)

    def test_reject(self):
        with self.assertRaises(ValueError):
            SamplingPlan.prepare(self.grid, self.data[8] * 0)
        with self.assertRaises(ValueError):
            SamplingPlan.prepare(self.grid, self.data[8] * np.nan)
        with self.assertRaises(ValueError):
            estimate_motion(self.data, self.grid, reference_index=len(self.data))
        with self.assertRaises(ValueError):
            estimate_motion(self.data, self.grid, batch=0)
        with self.assertRaises(ValueError):
            estimate_motion(self.data, self.grid, reference_index=8, reference_zyx=self.data[8])
        self.aff[0, 1] = .1
        with self.assertRaises(ValueError):
            _ = Grid(self.grid.shape, self.aff).axes

    def test_center_and_direction(self):
        vectors = np.array([[1., 2., 3., 0., 0., 5.]])
        series = MotionSeries.from_vectors(vectors, self.grid, None, None, np.array([False]), "base", "test")
        t = series.pull_ras[0]
        np.testing.assert_allclose(t[:3, :3] @ self.grid.center + t[:3, 3] - self.grid.center, [-1, 2, 3])
        self.assertGreater(t[0, 1], 0)
        self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1.)

    def test_no_cuda_import(self):
        subprocess.run([sys.executable, "-c", "import sys,warpprep.api; assert 'torch' not in sys.modules"], check=True)

    def test_recover_job_exception(self):
        with Runtime(max_pending=1) as runtime:
            f = runtime.submit(int, "abc")
            with self.assertRaises(ValueError):
                f.result()
            self.assertEqual(runtime.submit(int, "3").result(), 3)

    def test_nifti_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.nii.gz"
            nib.save(nib.Nifti1Image(self.data.T, self.aff), path)
            x = FrameSource.open(path)
            np.testing.assert_array_equal(x.data, self.data)
            nib.save(nib.Nifti1Image(self.data[0].T, np.eye(4)), root / "ref.nii")
            with self.assertRaises(ValueError):
                register(path, root / "bad", reference=root / "ref.nii")
            self.assertFalse((root / "bad").exists())


@unittest.skipUnless(os.getenv("WARPPREP_TEST_CUDA") == "1", "set WARPPREP_TEST_CUDA=1")
class TestGPU(unittest.TestCase):
    def test_paths(self):
        data, affine = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "in.nii"
            nib.save(nib.Nifti1Image(data.T, affine), path)
            a = register(path, root / "api", batch=4, write_corrected=True)
            with self.assertRaises(FileExistsError):
                register(path, root / "api")
            out = nib.load(root / "api" / "corrected.nii")
            np.testing.assert_array_equal(out.dataobj[..., 8], data[8].T)
            self.assertEqual(json.loads((root / "api" / "receipt.json").read_text())["frames"], len(data))
            with Runtime() as runtime:
                b = runtime.submit(register, path, root / "async", batch=7).result()
            np.testing.assert_array_equal(a.pull_ras, b.pull_ras)
            self.assertFalse((root / "async" / "corrected.nii").exists())
            subprocess.run([sys.executable, "-m", "warpprep.api.cli", "motion", str(path), str(root / "cli")], check=True)
            np.testing.assert_array_equal(a.pull_ras, np.load(root / "cli/poses.npz")["pull_ras"])
            np.testing.assert_array_equal(a.pull_ras[8], np.eye(4))
            self.assertLess(a.pull_ras[2, 0, 3], -1)
            nib.save(nib.Nifti1Image(data[0].T, affine), root / "ref.nii")
            c = register(path, root / "ext", reference=root / "ref.nii")
            self.assertIsNone(c.reference_index)
            self.assertGreater(np.linalg.norm(c.pull_ras[8] - np.eye(4)), .2)
            data[-1, 0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                estimate_motion(data, Grid(data.shape[:0:-1], affine))
