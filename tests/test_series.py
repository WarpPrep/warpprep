import gzip
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import nibabel as nb
import numpy as np

from warpprep.io.series import make_header, ordered_sink, read_frames
from warpprep.ops.resample import PullSeries
from warpprep.runtime.pipeline import stream_ordered


class TestSeries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.data = np.arange(5*6*7*11, dtype="f4").reshape((5, 6, 7, 11))
        self.img = nb.Nifti1Image(self.data, np.diag([-2., 2., 2., 1.]))
        self.img.header.set_zooms((2, 2, 2, .75))
        self.img.header.set_xyzt_units("mm", "sec")
        self.hdr = make_header(self.img.slicer[..., 0], self.img)

    def write(self, path, fail=-1, verify=False):
        def run(i, frame):
            if i == fail:
                raise RuntimeError("Device lost")
            if not i % 3:
                time.sleep(.002)
            return frame, {}

        with ordered_sink(path, self.hdr, verify=verify) as send:
            return stream_ordered(np.moveaxis(self.data, 3, 0), [run]*4, send)

    def test_tail_and_restart(self):
        for suffix in (".nii", ".nii.gz"):
            path = self.folder / ("series" + suffix)
            with self.assertRaises(RuntimeError):
                self.write(path, fail=6)
            self.assertFalse(path.exists())
            self.assertFalse(list(self.folder.glob(".pending-*")))
            result = self.write(path, verify=True)
            self.assertEqual([r["frame"] for r in result["frames"]], list(range(11)))
            image = nb.load(path)
            np.testing.assert_array_equal(image.get_fdata(), self.data)
            self.assertEqual(image.header.get_zooms()[-1], .75)
            np.testing.assert_allclose(image.affine, self.img.affine)
            flipped = np.stack(list(read_frames(path, image, (0,))), axis=-1)
            np.testing.assert_array_equal(flipped, self.data[::-1])
            with self.assertRaises(FileExistsError):
                self.write(path)

    def test_no_publish(self):
        path = self.folder / "file.nii"
        with patch("warpprep.io.series.shutil.disk_usage") as usage:
            usage.return_value.free = 2
            with self.assertRaises(OSError):
                self.write(path)
        with self.assertRaises(KeyboardInterrupt):
            with ordered_sink(path, self.hdr) as send:
                send(0, self.data[..., 0])
                raise KeyboardInterrupt()
        with self.assertRaises(ValueError):
            with ordered_sink(path, self.hdr) as send:
                send(1, self.data[..., 1])
        with self.assertRaises(ValueError):
            with ordered_sink(path, self.hdr):
                pass
        with patch("warpprep.io.series.os.fsync", side_effect=OSError("Write failed")):
            with self.assertRaises(OSError):
                self.write(path)
        self.assertFalse(path.exists())

    def test_default_no_readback(self):
        path = self.folder / "file.nii.gz"
        with patch("warpprep.io.series.nb.load", side_effect=AssertionError):
            self.write(path)
        with gzip.open(path, "rb") as f:
            self.assertEqual(len(f.read()), self.data.nbytes+352)

    def test_pull_and_field(self):
        grid = np.indices((5, 6, 7), dtype=float)
        poses = np.eye(4)[None]
        poses[0, 0, 3] = 1
        field = np.full((5, 6, 7), 2, dtype=np.float32)
        job = PullSeries(grid, poses, field, 1, -.5, True, order=1)
        frame = self.data[..., 0]
        out, _ = job.cpu_lane()(0, frame)
        np.testing.assert_array_equal(out[:-1, 1:], frame[1:, :-1])
        np.testing.assert_array_equal(out[-1], 0.)
        with self.assertRaises(ValueError):
            PullSeries(grid, poses, field[:-1])
