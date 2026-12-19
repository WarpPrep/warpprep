"""Lane calibration is explicit and performed only on a development series."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
from statistics import median
import tempfile
import zlib

import nibabel as nb
import numpy as np


def select_slots(seconds):
    """Prefer fewer lanes unless both runs improve and median savings reach 5%."""
    active = 1
    if 1 not in seconds:
        raise ValueError("A single-lane baseline is required")
    for n in sorted(seconds):
        if n not in (1, 2, 4, 8) or len(seconds[n]) != 2 or not all(
                np.isfinite(t) and t > 0 for t in seconds[n]):
            raise ValueError("Expected two positive times per lane count")
        gains = [1.-a/b for a, b in zip(seconds[n], seconds[active])]
        if min(gains) > 0 and median(gains) >= .05:
            active = n
    return active


def profile_key(request, output, device, *, threads=1, pigz=None, verify=False,
                level=1, decoder="gzip", prefetch=0):
    import cupy as cp

    source, ref = (nb.load(request[k]) for k in ("in_file", "ref_file"))
    binary = shutil.which(pigz) if pigz else None
    if pigz and not binary:
        raise FileNotFoundError(pigz)
    key = dict(
        schema=2, decoder=decoder, prefetch=prefetch,
        decoder_version=version("isal") if decoder == "isal" else zlib.ZLIB_RUNTIME_VERSION,
        gpu=bytes(cp.cuda.runtime.getDeviceProperties(device)["uuid"]).hex(),
        cuda=cp.cuda.runtime.runtimeGetVersion(), driver=cp.cuda.runtime.driverGetVersion(),
        cupy=cp.__version__, numpy=np.__version__, fmriprep=version("fmriprep"),
        source_shape=list(source.shape[:3]), target_shape=list(ref.shape[:3]),
        source_dtype=str(source.get_data_dtype()), input_gz=str(request["in_file"]).endswith(".gz"),
        output_gz=str(output).endswith(".gz"), verify=verify, threads=threads, level=level,
        compression=hashlib.sha256(Path(binary).read_bytes()).hexdigest() if binary
        else zlib.ZLIB_RUNTIME_VERSION,
        order=request.get("order", 3), mode=request.get("mode", "grid-constant"),
        sdc=bool(request.get("fieldmap")), jacobian=bool(request.get("jacobian", False)),
    )
    from ..adapters import series
    from ..io import series as io
    from ..ops import resample
    from . import fanout, pipeline
    key["implementation"] = [hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                             for m in (series, io, resample, pipeline, fanout)]
    return key


def lookup(profile, key, *, fallback=1):
    """Profiles are advisory. No hidden calibration on the user's input."""
    doc = json.loads(Path(profile).read_text())
    if key != doc["key"]:
        return fallback
    return select_slots({int(k): v for k, v in doc["seconds"].items()})


def calibrate(request, output, directory, device, *, threads=1, pigz=None, verify=False,
                level=1, decoder="gzip", prefetch=0):
    """Use a short representative series. Never change the final output path."""
    from ..adapters.series import resample
    from ..io.series import read_frames

    kw = dict(threads=threads, pigz=pigz, level=level, verify=verify,
              decoder=decoder, prefetch=prefetch)
    key = profile_key(request, output, device, **kw)
    suffix = ".nii.gz" if key["output_gz"] else ".nii"
    seconds = {n: [] for n in (1, 2, 4, 8)}
    expected = None
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / ("calibration" + suffix)
        for i, n in enumerate([1, 1, 2, 4, 8, 8, 4, 2, 1]):
            if n not in seconds:
                continue
            try:
                record = resample(request, path, device=device, slots=n, **kw)
            except MemoryError:
                if n == 1:
                    raise
                seconds.pop(n, None)
                continue
            if i:
                seconds[n].append(record["total_s"])
            h = hashlib.sha256()
            for frame in read_frames(path, nb.load(path)):
                h.update(frame.ravel(order="F").view("u1"))
            if expected is None:
                expected = h.digest()
            if h.digest() != expected:
                raise ValueError("Lane count changed the sampled values")
            path.unlink()
    return dict(key=key, seconds=seconds, slots=select_slots(seconds))
