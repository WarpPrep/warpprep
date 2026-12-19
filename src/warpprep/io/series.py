"""Forward-only source access and atomic, in-order NIfTI delivery."""
from contextlib import contextmanager
from pathlib import Path
import gzip
import os
import shutil
import subprocess
import tempfile

import nibabel as nb
import numpy as np


def read_frames(path, image, flips=(), *, decoder="gzip"):
    """Decode once, even for a compressed source. Header scaling precedes interpolation."""
    proxy = image.dataobj
    shape = image.shape
    if len(shape) != 4 or shape[3] < 1 or getattr(proxy, "order", None) != "F":
        raise ValueError("Expected a file-backed 4D NIfTI")
    dtype = np.dtype(proxy.dtype)
    if dtype.kind not in "fiu":
        raise TypeError("Unsupported voxel type")
    if decoder not in ("gzip", "isal"):
        raise ValueError("Unsupported input decoder")
    compressed = str(path).endswith(".gz")
    opener = gzip.open if compressed else open
    if compressed and decoder == "isal":
        from isal import igzip
        opener = igzip.open
    size = int(np.prod(shape[:3])) * dtype.itemsize
    with opener(path, "rb") as source:
        source.seek(int(proxy.offset))
        for i in range(shape[3]):
            raw = source.read(size)
            if len(raw) != size:
                raise EOFError(f"Truncated source at frame {i}")
            data = np.frombuffer(raw, dtype=dtype).reshape(shape[:3], order="F")
            if proxy.slope != 1.0 or proxy.inter != 0.0:
                data = nb.volumeutils.apply_read_scaling(data, proxy.slope, proxy.inter)
            if flips:
                data = np.flip(data, axis=flips)
            yield np.asfortranarray(data, dtype=np.float32)
        if compressed:
            source.read(1)  # let gzip check the input trailer


def make_header(template, series):
    if not isinstance(template, nb.Nifti1Image) or isinstance(template, nb.Nifti2Image):
        raise ValueError("NIfTI-1 target required")
    shape = (*template.shape[:3], series.shape[3])
    header = template.header.copy()
    header.extensions.clear()
    header.set_data_shape(shape)
    header.set_zooms((*template.header.get_zooms()[:3], series.header.get_zooms()[3]))
    header.set_xyzt_units(template.header.get_xyzt_units()[0], series.header.get_xyzt_units()[1])
    header.set_data_dtype("<f4")
    header.set_slope_inter(1.0, 0.0)
    header.set_data_offset(352)
    if header.endianness != "<":
        header = header.as_byteswapped("<")
    return header


def _emit(file, data):
    view = memoryview(data).cast("B")
    while view:
        n = file.write(view)
        if not n:
            raise OSError("No progress writing NIfTI")
        view = view[n:]


@contextmanager
def ordered_sink(path, header, *, pigz=None, threads=1, level=1, verify=False):
    """Publish only complete outputs. A previous result is never replaced."""
    path = Path(path)
    gz = path.name.endswith(".nii.gz")
    if not (gz or path.name.endswith(".nii")) or threads < 1 or not 1 <= level <= 9:
        raise ValueError("Invalid NIfTI path or compression settings")
    shape = header.get_data_shape()
    expected = 352 + int(np.prod(shape)) * 4
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if shutil.disk_usage(path.parent).free < expected * (1.01 if gz else 1.0):
        raise OSError("Insufficient output space")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".pending-") as tmp:
        part = Path(tmp) / path.name
        with part.open("xb") as file:
            compressor = None
            if gz and pigz:
                compressor = subprocess.Popen(
                    [pigz, "-n", "-c", f"-{level}", "-p", str(threads)], stdin=subprocess.PIPE,
                    stdout=file,
                )
                writer = compressor.stdin
            elif gz:
                writer = gzip.GzipFile(filename="", fileobj=file, mode="wb",
                                       compresslevel=level, mtime=0)
            else:
                writer = file
            next_frame = 0

            def send(index, data):
                nonlocal next_frame
                if index != next_frame or index >= shape[3] or data.shape != shape[:3]:
                    raise ValueError("Invalid shape, frame order or count")
                if data.dtype != np.dtype("<f4") or not np.isfinite(data).all():
                    raise ValueError("Expected finite float32 data")
                _emit(writer, data.ravel(order="F"))
                next_frame += 1

            try:
                _emit(writer, header.binaryblock + bytes(4))
                yield send
                if next_frame != shape[3]:
                    raise ValueError("Incomplete series")
            finally:
                try:
                    if writer is not file:
                        writer.close()
                finally:
                    if compressor is not None and compressor.wait():
                        raise OSError("Compression failed")
            file.flush()
            if not gz and file.tell() != expected:
                raise OSError("Truncated output")
            os.fsync(file.fileno())
        if verify:
            check = nb.load(part)
            if check.shape != shape or not np.allclose(check.affine, header.get_best_affine()):
                raise ValueError("Output grid mismatch")
            for frame in read_frames(part, check):
                if not np.isfinite(frame).all():
                    raise ValueError("Nonfinite output")
        os.link(part, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
