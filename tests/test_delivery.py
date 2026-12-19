import gzip
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nb
import numpy as np

from warpprep.io.delivery import bold_header, derivative_writer, publish_compressed
from warpprep.io.series import make_header


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "in.nii.gz"
        self.out = self.path.with_name("out.nii.gz")
        data = np.arange(4 * 5 * 6 * 3, dtype="<f4").reshape(4, 5, 6, 3)
        self.data = data
        image = nb.Nifti1Image(data, np.diag([-2., 2., 3., 1.]))
        self.header = make_header(image.slicer[..., 0], image)

    def write(self):
        with derivative_writer(self.path, self.header, code=2, repetition_time=1.5) as (push, receipts):
            for i in range(self.data.shape[3]):
                push(i, self.data[..., i])
            self.assertFalse(receipts)
        record, = receipts
        return record

    def test_stream(self):
        record = self.write()
        self.assertEqual(publish_compressed(record, self.path, self.out), self.path.stat().st_size)
        self.assertFalse(os.path.samefile(self.path, self.out))
        self.assertEqual(self.path.read_bytes(), self.out.read_bytes())
        self.assertEqual(gzip.decompress(self.out.read_bytes())[:348], record.header)
        nii = nb.load(self.out)
        self.assertEqual(nii.header.get_xyzt_units(), ("mm", "sec"))
        self.assertEqual(nii.header.get_zooms()[-1], 1.5)
        self.assertEqual(self.header.get_xyzt_units(), ("unknown", "unknown"))
        self.assertEqual(int(nii.header["qform_code"]), 2)
        self.assertEqual(int(nii.header["sform_code"]), 2)
        np.testing.assert_array_equal(nii.get_fdata(), self.data)
        with self.assertRaises(FileExistsError):
            publish_compressed(record, self.path, self.out)

    def test_interrupted(self):
        with self.assertRaises(RuntimeError):
            with derivative_writer(self.path, self.header, code=2, repetition_time=1.) as (push, done):
                push(0, self.data[..., 0])
                raise RuntimeError("stopped")
        self.assertFalse(done)
        self.assertFalse(self.path.exists())

    def test_copy_fault(self):
        record = self.write()
        with patch("shutil.copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                publish_compressed(record, self.path, self.out)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_changed_source(self):
        record = self.write()
        with self.path.open("r+b") as f:
            f.truncate(10)
        with self.assertRaises(ValueError):
            publish_compressed(record, self.path, self.out)
        self.assertFalse(self.out.exists())

    def test_ineligible(self):
        for code, tr in [(0, 1.), (4, float("nan")), (4, -1.), (True, 1.)]:
            with self.assertRaises(ValueError):
                bold_header(self.header, code=code, repetition_time=tr)
        for mutate in [lambda h: h.set_slope_inter(2., 0.),
                       lambda h: h.set_data_dtype("int16"),
                       lambda h: h.set_xyzt_units("mm", "msec"),
                       lambda h: h.extensions.append(nb.nifti1.Nifti1Extension(6, b"test"))]:
            hdr = self.header.copy()
            mutate(hdr)
            with self.assertRaises(ValueError):
                bold_header(hdr, code=4, repetition_time=1.0)
