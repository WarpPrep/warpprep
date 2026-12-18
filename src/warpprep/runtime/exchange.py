"""Optional one-shot handoff between trusted CPU and CUDA workers on shared storage."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid

import nibabel as nib

from ..core.geometry import Grid


def _write(path, payload):
    target = Path(path)
    tmp = target.with_name("." + target.name + ".part")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(target)


def _handoff(root, source, stem):
    name = Path(source).name
    ending = next((e for e in (".nii.gz", ".nii") if name.endswith(e)), None)
    if ending is None:
        raise ValueError("Expected a NIfTI input")
    out = root / (stem + ending)
    shutil.copyfile(source, out)
    return out.name


def _device_uuid(device):
    """Query the driver using the visible CUDA ordinal, including device remapping."""
    import torch

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    lib = ctypes.CDLL("libcuda.so.1")
    uid = (ctypes.c_ubyte * 16)()
    handle = ctypes.c_int()
    if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(handle), index)
            or lib.cuDeviceGetUuid(ctypes.byref(uid), handle)):
        raise RuntimeError("Cannot identify the CUDA device")
    return "GPU-" + str(uuid.UUID(bytes=bytes(uid)))


def _validate_ack(ack, job, frames, expected_uuid):
    if (ack.get("job") != job or ack.get("backend") != "cuda"
            or ack.get("frames") != frames or not ack.get("device_uuid")
            or (expected_uuid and ack["device_uuid"] != expected_uuid)):
        raise ValueError("Wrong job, device, backend or frame count")


def _requests(base, stream):
    # Directory listings can lag on shared filesystems. The append log is only
    # a wakeup hint. A rename claims a job, and scanning recovers lost hints.
    with stream.open("rb") as f:
        hints = f.readlines()
    names = {line.strip().decode("ascii") for line in hints if len(line) == 33}
    paths = {base / name / "ready.json" for name in names
             if len(name) == 32 and all(c in "0123456789abcdef" for c in name)}
    return sorted(paths | set(base.glob("*/ready.json")))


def submit_shared(queue, scan, reference, dest, *, timeout=900, sampling="anatomical",
                  expected_uuid=None):
    """Stage one run in a restricted queue. Keep failed inputs for explicit recovery."""
    root = Path(queue).resolve(strict=True)
    target = Path(dest)
    if timeout <= 0 or target.exists() or sampling not in ("stored", "anatomical"):
        raise ValueError("Invalid timeout, output or sampling")
    job = root / uuid.uuid4().hex
    job.mkdir(mode=0o700)
    info = dict(
        schema=1, job=job.name, sampling=sampling,
        series=_handoff(job, scan, "series"), reference=_handoff(job, reference, "reference"),
    )
    finished = job / "finished"
    finished.touch()
    _write(job / "ready.json", info)
    with (root / "requests").open("ab") as f:
        f.write((job.name + "\n").encode("ascii"))
    deadline = time.monotonic() + timeout
    while not finished.read_bytes():
        if time.monotonic() > deadline:
            raise TimeoutError(f"Motion worker did not finish job {job.name}")
        time.sleep(.2)
    if finished.read_bytes() != b"1":
        raise RuntimeError(f"Motion worker failed for job {job.name}")
    ack = json.loads((job / "done.json").read_text())
    scan_image = nib.load(scan)
    _validate_ack(ack, job.name, scan_image.shape[3], expected_uuid)
    grid = Grid(scan_image.shape[:3], scan_image.affine)
    receipt = json.loads((job / "result" / "receipt.json").read_text())
    if (receipt["frames"] != scan_image.shape[3] or receipt["sampling"] != sampling
            or receipt["reference_kind"] != "external" or receipt["mode"] != "base"
            or receipt["backend"] != "cuda" or not grid.matches(Grid(receipt["shape_xyz"], receipt["affine"]))):
        raise ValueError("Unexpected motion result")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        for name in ("poses.npz", "receipt.json"):
            shutil.copyfile(job / "result" / name, stage / name)
        _write(stage / "worker.json", ack)
        os.rename(stage, target)
    # Drop only our temporary copies after accepting this response.
    (job / info["series"]).unlink()
    (job / info["reference"]).unlink()
    return ack


def serve(queue, *, limit, idle_timeout=900, device="cuda"):
    """Consume a bounded number of trusted requests. Never accepts arbitrary commands."""
    from ..api import register

    base = Path(queue).resolve(strict=True)
    if limit < 1 or idle_timeout <= 0:
        raise ValueError("Positive limit and idle timeout required")
    uid = _device_uuid(device)
    stream = base / "requests"
    stream.touch(exist_ok=True)
    seen = set()
    completed = 0
    last = time.monotonic()
    while completed < limit:
        for ready in _requests(base, stream):
            if ready in seen:
                continue
            job = ready.parent
            if job.is_symlink() or job.resolve().parent != base or ready.is_symlink():
                raise ValueError("Invalid queue entry")
            try:
                ready.rename(job / "claimed.json")
                seen.add(ready)
            except FileNotFoundError:
                continue
            try:
                task = json.loads((job / "claimed.json").read_text())
                if task.get("schema") != 1 or task.get("job") != job.name:
                    raise ValueError("Invalid request")
                for stem in ("series", "reference"):
                    if task[stem] not in (stem + ".nii", stem + ".nii.gz") or (job / task[stem]).is_symlink():
                        raise ValueError("Invalid input name")
                t = time.monotonic()
                result = register(job / task["series"], job / "result", reference=job / task["reference"],
                                  sampling=task["sampling"], device=device)
                ack = dict(job=job.name, device_uuid=uid, backend=result.backend, frames=len(result.pull_ras),
                           elapsed=time.monotonic() - t, pid=os.getpid())
                _write(job / "done.json", ack)
                (job / "finished").write_bytes(b"1")
            except BaseException as exc:
                _write(job / "error.json", dict(job=job.name, error=type(exc).__name__))
                (job / "finished").write_bytes(b"0")
                raise
            completed += 1
            last = time.monotonic()
            if completed == limit:
                return completed
        if time.monotonic() - last > idle_timeout:
            raise TimeoutError("Worker idle timeout")
        time.sleep(.2)
