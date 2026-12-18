"""Read existing scanner-RAS segmentations. No training or implicit label conversion."""
from dataclasses import dataclass

import nibabel as nb
import numpy as np
from scipy.ndimage import affine_transform

from ..core.geometry import Grid


def _integer_labels(image):
    data = np.asanyarray(image.dataobj)
    if (data.ndim != 3 or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or np.min(data) < 0 or np.max(data) > np.iinfo(np.int32).max
            or not np.array_equal(data, np.rint(data))):
        raise ValueError("Require finite, non-negative integer labels in a 3D volume")
    return data.astype(np.int32, copy=False)


def _centroid(data, affine, codes):
    coords = np.argwhere(np.isin(data, codes))
    if not len(coords):
        raise ValueError("Missing required label")
    return nb.affines.apply_affine(affine, coords.mean(0))


@dataclass
class Parcellation:
    """Discrete labels, in millimetres and with an explicit atlas dictionary."""

    image: nb.Nifti1Image
    labels: dict

    @classmethod
    def restore(cls, segmentation, reference, dictionary):
        """Nearest neighbor only. Inputs must already share the same scanner RAS frame."""
        data = _integer_labels(segmentation)
        source = Grid(segmentation.shape, segmentation.affine)
        target = Grid(reference.shape, reference.affine)
        if not isinstance(reference, nb.Nifti1Image):
            raise ValueError("Require a 3D NIfTI reference")
        unknown = set(map(int, np.unique(data))) - set(dictionary)
        if unknown:
            raise ValueError("Input labels not represented in dictionary")
        lookup = np.linalg.solve(source.affine, target.affine)
        out = affine_transform(data, lookup, output_shape=target.shape,
                               order=0, mode="constant", cval=0, prefilter=False)
        if 0 not in dictionary or not np.any(out):
            raise ValueError("Require zero background and nonempty target overlap")
        image = nb.Nifti1Image(out, target.affine, dtype=np.int32)
        image.header.set_xyzt_units("mm")
        image.header.set_intent("label")
        q, qcode = reference.get_qform(coded=True)
        image.set_qform(q, int(qcode))
        s, scode = reference.get_sform(coded=True)
        image.set_sform(s if scode else target.affine, int(scode) or 1)
        return cls(image, dict(dictionary))

    def check_pairs(self, pairs):
        """Check expected left/right centroid ordering in physical coordinates."""
        data = _integer_labels(self.image)
        result = []
        for left, right in pairs:
            if not left or not right or set(left) & set(right):
                raise ValueError("Expected disjoint bilateral label sets")
            a = _centroid(data, self.image.affine, left)
            b = _centroid(data, self.image.affine, right)
            if a[0] >= b[0]:
                raise ValueError("Unexpected hemisphere ordering")
            result.append((a, b))
        return result

    def dice(self, other, groups):
        """Only compare explicitly matched groups in the same grid. Empty pairs are missing."""
        if self.image.shape != other.image.shape or not np.allclose(
                self.image.affine, other.image.affine, atol=1e-5, rtol=0):
            raise ValueError("Compare on a common reference grid")
        x, y = _integer_labels(self.image), _integer_labels(other.image)
        scores = {}
        for name, (a, b) in groups.items():
            if set(a)-self.labels.keys() or set(b)-other.labels.keys():
                raise ValueError("Unknown group labels")
            left, right = np.isin(x, a), np.isin(y, b)
            denom = int(left.sum()+right.sum())
            scores[name] = None if not denom else float(2*(left & right).sum()/denom)
        return scores
