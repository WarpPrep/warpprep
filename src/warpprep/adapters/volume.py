"""Opt-in fMRIPrep 25.2.5 volume interface for a local CUDA worker."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from fmriprep.interfaces.resampling import ResampleSeries, ResampleSeriesInputSpec
import nibabel as nb
from nipype.interfaces.base import File, traits
from nipype.utils.filemanip import fname_presuffix

from ..runtime.device import device_uuid
from .series import resample


class _VolumeInputs(ResampleSeriesInputSpec):
    warp_uuid = traits.Str(mandatory=True, desc="Expected local CUDA UUID")
    warp_slots = traits.Range(1, 8, value=4, usedefault=True)
    warp_threads = traits.Range(1, 32, value=4, usedefault=True)
    warp_pigz = File(exists=True, copyfile=False)
    warp_profile = File(exists=True, copyfile=False)
    warp_verify = traits.Bool(False, usedefault=True)


@contextmanager
def _device(identifier):
    """Serialize volume workers sharing a visible GPU within this user and host."""
    if not identifier.startswith("GPU-"):
        raise ValueError("A full GPU UUID is required")
    address = uuid.UUID(identifier[4:])
    path = Path(tempfile.gettempdir()) / f"warpprep-{os.getuid()}-{address}.lock"
    handle = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        import cupy as cp
        for i in range(cp.cuda.runtime.getDeviceCount()):
            if device_uuid(i) != address:
                continue
            with cp.cuda.Device(i):
                pool = cp.get_default_memory_pool()
                prior = pool.get_limit()
                pool.set_limit(size=min(prior or (6 << 30), 6 << 30))
                try:
                    yield i
                finally:
                    pool.free_all_blocks()
                    pool.set_limit(size=prior)
            return
        raise RuntimeError("Configured volume GPU is not visible")
    finally:
        os.close(handle)


def eligibility(request):
    if not request.get("transforms"):
        return "no transform series"
    if request.get("output_data_type", "float32") != "float32":
        return "output type"
    if request.get("order", 3) not in (1, 3) or not request.get("prefilter", True):
        return "interpolation"
    if request.get("mode", "grid-constant") not in ("grid-constant", "constant"):
        return "boundary mode"
    if request.get("cval", 0.) != 0.:
        return "boundary value"
    if any(request.get("inverse", [])):
        return "inverse requested"
    source = nb.load(request["in_file"])
    if source.ndim != 4 or source.shape[3] < 2 or nb.load(request["ref_file"]).ndim != 3:
        return "unsupported dimensions"
    return None


def _save_receipt(runtime, stats):
    """Persist the execution record in the node report retained by Nipype."""
    report = Path(runtime.cwd) / "_report"
    report.mkdir(exist_ok=True)
    (report / "warpprep-volume.json").write_text(json.dumps(stats, indent=1))


class StreamingSeries(ResampleSeries):
    """Preserve the upstream input/output contract. Errors never silently switch device."""

    input_spec = _VolumeInputs

    def _run_interface(self, runtime):
        start = time.monotonic()
        opts = self.inputs.get_traitsfree()
        cfg = {key[5:]: opts.pop(key) for key in list(opts) if key.startswith("warp_")}
        reason = eligibility(opts)
        if reason:
            result = super()._run_interface(runtime)
            _save_receipt(runtime, dict(backend="stock", reason=reason))
            return result
        path = fname_presuffix(opts["in_file"], suffix="resampled", newpath=runtime.cwd)
        identifier = cfg.pop("uuid")
        with _device(identifier) as device:
            wait = time.monotonic()-start
            profile = cfg.pop("profile", None)
            if profile:
                from ..runtime.calibration import lookup, profile_key
                cfg.pop("slots")
                key = profile_key(opts, path, device, **cfg)
                cfg["slots"] = lookup(profile, key)
            stats = resample(opts, path, device=device, **cfg)
        stats.update(device_uuid=identifier, wait_and_setup_s=wait, pid=os.getpid(),
                     wall_s=time.monotonic()-start, output=path)
        _save_receipt(runtime, stats)
        self._results["out_file"] = path
        return runtime
