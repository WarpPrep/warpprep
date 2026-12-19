import gzip
import importlib.util
from pathlib import Path
import tempfile
import unittest

import nibabel as nb
import numpy as np

from warpprep.io.series import read_frames


class DecoderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "src.nii.gz"
        self.data = np.arange(3*5*7*11, dtype="<i2").reshape(3, 5, 7, 11)
        img = nb.Nifti1Image(self.data, np.eye(4))
        img.header.set_slope_inter(.5, 7.)
        nb.save(img, self.path)
        self.img = nb.load(self.path)

    def check_decoder(self, name):
        def read():
            return np.stack(list(read_frames(self.path, self.img, (0, 2), decoder=name)), axis=-1)

        expected = np.flip(self.data * .5 + 7., axis=(0, 2))
        actual = read()
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, expected)
        original = self.path.read_bytes()
        corrupted = bytearray(original)
        corrupted[-8] ^= 1
        raw = gzip.decompress(original)
        for payload in (original[:-6], gzip.compress(raw[:-1]), corrupted):
            self.path.write_bytes(payload)
            with self.assertRaises((OSError, EOFError)):
                read()

    def test_unknown(self):
        with self.assertRaises(ValueError):
            next(read_frames(self.path, self.img, decoder="other"))

    def test_gzip(self):
        self.check_decoder("gzip")

    @unittest.skipUnless(importlib.util.find_spec("isal"), "requires the fast-gzip extra")
    def test_isal(self):
        self.check_decoder("isal")
