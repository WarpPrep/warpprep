"""NIfTI read and write boundaries. File axes are never silently permuted."""
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from ..core.geometry import Grid


@dataclass
class FrameSource:
    grid: Grid
    data: np.ndarray
    image: nib.spatialimages.SpatialImage

    @classmethod
    def open(cls, path, *, reference=False):
        image = nib.load(str(path))
        if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError("Expected NIfTI")
        if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError("Convert the spatial units to millimeters first")
        if not (int(image.header["qform_code"]) or int(image.header["sform_code"])):
            raise ValueError("No coded spatial transform")
        grid = Grid(image.shape[:3], image.affine)
        if reference:
            if len(image.shape) != 3 and image.shape[3:] != (1,):
                raise ValueError("Use a 3D reference image")
        elif len(image.shape) != 4 or image.shape[3] <= 0:
            raise ValueError("Expected a 4D input series")
        data = image.get_fdata(dtype=np.float32, caching="unchanged").T
        if reference and data.ndim == 4:
            data = data[0]
        return cls(grid, np.ascontiguousarray(data), image)

    def save_corrected(self, path, data_tzyx):
        if self.data.shape != data_tzyx.shape:
            raise ValueError("Incorrect output dimensions")
        hdr = self.image.header.copy()
        hdr.set_data_dtype(np.float32)
        out = type(self.image)(data_tzyx.T, self.image.affine, hdr)
        out.header.set_slope_inter(1., 0.)
        nib.save(out, Path(path))
