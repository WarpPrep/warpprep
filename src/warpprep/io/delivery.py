"""Optional single-writer delivery of a complete, already compressed BOLD series."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os
import shutil
import stat
import tempfile

import nibabel as nb
import numpy as np

from .series import ordered_sink


def bold_header(header, *, code, repetition_time):
    """Prepare a 4D BOLD output header before serialization, leaving the input intact.

    The caller obtains code and repetition_time from the output space and BIDS
    metadata. Only the little-endian, unscaled NIfTI-1 stream format is eligible.
    """
    if type(header) is not nb.Nifti1Header or not header.is_single:
        raise ValueError("Expected a single-file NIfTI-1 header")
    if header.endianness != "<" or header.get_data_dtype() != np.dtype("<f4"):
        raise ValueError("Expected little-endian float32")
    if header.extensions or header.get_data_offset() != 352:
        raise ValueError("Extended or nonstandard header")
    if header.get_slope_inter() != (1.0, 0.0):
        raise ValueError("Expected unscaled data")
    if len(header.get_data_shape()) != 4 or min(header.get_data_shape()) < 1:
        raise ValueError("Expected a nonempty 4D series")
    if type(code) is not int or code not in (1, 2, 4):
        raise ValueError("Unsupported output space code")
    if isinstance(repetition_time, bool) or not np.isfinite(repetition_time) or repetition_time <= 0:
        raise ValueError("Expected a positive repetition time in seconds")
    spatial, temporal = header.get_xyzt_units()
    if spatial not in ("mm", "unknown") or temporal not in ("sec", "unknown"):
        raise ValueError("Convert units before preparing a derivative")
    affine = header.get_best_affine()
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) < 3:
        raise ValueError("Invalid spatial transform")
    codes = int(header["qform_code"]), int(header["sform_code"])
    if not any(codes):
        raise ValueError("Expected a coded spatial transform")
    result = header.copy()
    zooms = header.get_zooms()
    if ((spatial, temporal) != ("mm", "sec") or codes != (code, code)
            or zooms[3] != repetition_time):
        result.set_qform(affine, code)
        result.set_sform(affine, code)
        result.set_xyzt_units("mm", "sec")
        result.set_zooms((*zooms[:3], repetition_time))
    if not np.all(np.isfinite(result.get_zooms())) or min(result.get_zooms()) <= 0:
        raise ValueError("Unrepresentable NIfTI zooms")
    return result


def _identity(s):
    if not stat.S_ISREG(s.st_mode):
        raise ValueError("Expected a regular series file")
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@dataclass(frozen=True)
class CompletedSeries:
    """Completion record from a trusted writer. Never import this from user data."""

    source: Path
    identity: tuple
    header: bytes

    def check(self, source):
        path = Path(source).absolute()
        if path != self.source or self.identity != _identity(path.lstat()):
            raise ValueError("The completed series was changed or replaced")


@contextmanager
def derivative_writer(path, header, *, code, repetition_time, **options):
    """Yield (send, receipts). Only a successful exit appends one completion record."""
    path = Path(path).absolute()
    if not path.name.endswith(".nii.gz"):
        raise ValueError("Expected a compressed NIfTI")
    final = bold_header(header, code=code, repetition_time=repetition_time)
    records = []
    with ordered_sink(path, final, **options) as send:
        yield send, records
    records.append(CompletedSeries(path, _identity(path.lstat()), final.binaryblock))


def publish_compressed(record, source, target):
    """Copy a trusted compressed stream once, without decoding or aliasing its input.

    Use in a fresh private output tree. A caller publishing multiple files must
    commit the tree or record success only after sidecars also succeed.
    """
    record.check(source)
    path = Path(target)
    if not path.name.endswith(".nii.gz"):
        raise ValueError("Compression mismatch")
    if os.path.lexists(path):
        raise FileExistsError(path)
    size = record.identity[2]
    if shutil.disk_usage(path.parent).free < size:
        raise OSError("Insufficient disk space for a compressed copy")
    with open(source, "rb") as reader:
        if _identity(os.fstat(reader.fileno())) != record.identity:
            raise ValueError("Source changed during open")
        prefix = reader.read(10)
        if (len(prefix) != 10 or prefix[:8] != b"\x1f\x8b\x08" + bytes(5)
                or prefix[8] not in (0, 2, 4) or prefix[9] not in (3, 255)):
            raise ValueError("Expected nameless, deterministic gzip")
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".delivery-") as file:
            file.write(prefix)
            shutil.copyfileobj(reader, file, length=2 << 20)
            file.flush()
            if file.tell() != size or _identity(os.fstat(reader.fileno())) != record.identity:
                raise OSError("Incomplete copy or concurrent source modification")
            record.check(source)
            os.fsync(file.fileno())
            os.link(file.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return size
