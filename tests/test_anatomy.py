import unittest

import nibabel as nb
import numpy as np

from warpprep.adapters.anatomy import Parcellation


class TestParcellation(unittest.TestCase):
    def test_axis_and_groups(self):
        data = np.zeros((9, 7, 8), np.float32)
        data[:3] = 2
        data[6:] = 3
        ref = nb.Nifti1Image(data, np.eye(4))
        flip = np.diag([-1., 1., 1., 1.])
        flip[0, 3] = data.shape[0]-1
        src = nb.Nifti1Image(data[::-1], flip)
        x = Parcellation.restore(src, ref, {0: "bg", 2: "L", 3: "R", 4: "x"})
        np.testing.assert_array_equal(data, x.image.get_fdata())
        x.check_pairs([([2], [3])])
        with self.assertRaises(ValueError):
            x.check_pairs([([3], [2])])
        with self.assertRaises(ValueError):
            Parcellation.restore(ref, ref, {0: "bg", 2: "L"})
        self.assertEqual(x.dice(x, {"both": ([2, 3], [2, 3]),
                                     "empty": ([4], [4])}), {"both": 1., "empty": None})
        data[0] = 3.1
        with self.assertRaises(ValueError):
            Parcellation.restore(ref, ref, {0: "bg", 2: "L", 3: "R"})

    def test_common_grid_and_background(self):
        data = np.ones((5, 4, 3), np.int16)
        ref = nb.Nifti1Image(data, np.eye(4))
        shifted = np.eye(4)
        shifted[0, 3] = 20
        other = nb.Nifti1Image(data, shifted)
        lut = {0: "bg", 1: "brain"}
        x = Parcellation.restore(ref, ref, lut)
        y = Parcellation.restore(other, other, lut)
        with self.assertRaises(ValueError):
            Parcellation.restore(ref, ref, {1: "brain"})
        with self.assertRaises(ValueError):
            Parcellation.restore(ref, other, lut)
        with self.assertRaises(ValueError):
            x.dice(y, {"brain": ([1], [1])})
        with self.assertRaises(ValueError):
            x.dice(x, {"unknown": ([1], [5])})
