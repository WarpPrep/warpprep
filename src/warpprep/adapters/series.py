"""Translate a single-echo volume request into a target-to-source sampling plan."""
from pathlib import Path
import time

import nibabel as nb
import numpy as np

from ..io.series import make_header, ordered_sink, read_frames
from ..ops.resample import PullSeries
from ..runtime.pipeline import stream_ordered


def prepare(*, in_file, ref_file, transforms, inverse=(False,), fieldmap=None,
            ro_time=None, pe_dir=None, jacobian=False, order=3, mode="grid-constant",
            cval=0., output_data_type="float32", prefilter=True, num_threads=None):
    """Accept fMRIPrep transform file order. Do not invert a dense field on demand."""
    from fmriprep.utils.transforms import load_transforms
    import nitransforms as nt

    if cval != 0 or output_data_type != "float32" or not prefilter:
        raise ValueError("Unsupported resampling configuration")
    if any(i and Path(p).suffix == ".h5" for i, p in zip(
            list(inverse)*len(transforms) if len(inverse) == 1 else inverse, transforms)):
        raise ValueError("Supply an explicit inverse warp")
    src, ref = nb.load(in_file), nb.load(ref_file)
    if src.ndim != 4 or ref.ndim != 3 or src.shape[3] < 2:
        raise ValueError("Expect a 4D time series and a 3D target")
    if bool(pe_dir) != bool(ro_time) or (fieldmap and not pe_dir):
        raise ValueError("Incomplete distortion correction metadata")
    affine = src.affine
    axis, readout, flips = 0, 0., ()
    if pe_dir:
        if pe_dir not in ("i", "j", "k", "i-", "j-", "k-") or not ro_time > 0:
            raise ValueError("Invalid phase encoding or total readout")
        axis = "ijk".index(pe_dir[0])
        polarity = nb.io_orientation(affine)[:, 1]
        flips = tuple(np.flatnonzero(polarity < 0))
        readout = float(ro_time) * polarity[axis] * (-1 if pe_dir.endswith("-") else 1)
        reindex = np.column_stack((np.arange(3), polarity))
        affine = affine @ nb.orientations.inv_ornt_aff(reindex, src.shape[:3])
        readout = float(readout)
    if fieldmap:
        field = nb.load(fieldmap)
        if field.shape != ref.shape or not np.allclose(field.affine, ref.affine, atol=1e-4, rtol=0):
            raise ValueError("A reconstructed field in the requested target grid is required")
        hz = field.get_fdata(dtype=np.float32)
    else:
        hz = np.zeros(ref.shape, np.float32)

    xfm = load_transforms(list(transforms), list(inverse))
    parts = list(xfm.transforms) if isinstance(xfm, nt.TransformChain) else [xfm]
    if not parts or not isinstance(parts[-1], nt.linear.LinearTransformsMapping):
        raise ValueError("Expected a motion series on the source end of the chain")
    motion = parts.pop()
    if any(isinstance(x, nt.linear.LinearTransformsMapping) for x in parts):
        raise ValueError("Cannot apply motion twice")
    to_voxel = np.linalg.inv(affine)
    poses = np.asarray([to_voxel @ m.matrix @ affine for m in motion])
    if len(poses) != src.shape[3]:
        raise ValueError("Frame count differs from motion length")
    world = nt.base.SpatialReference.factory(ref).ndcoords.astype(np.float32)
    fixed = nt.TransformChain([*parts, nt.Affine(to_voxel)])
    points = fixed.map(world).T.reshape(3, *ref.shape)
    sampling = PullSeries(points, poses, hz, axis, readout, bool(jacobian), order, mode)
    return src, flips, make_header(ref, src), sampling


def resample(request, output, *, slots=1, device=None, pigz=None, threads=1,
             level=1, verify=False, host_limit=4 << 30, device_limit=6 << 30,
             decoder="gzip", prefetch=0):
    """Process one complete run. Host and device budgets limit in-flight lanes."""
    t = time.monotonic()
    if not isinstance(slots, int) or slots < 1:
        raise ValueError("Supply a positive number of lanes")
    if type(prefetch) is not int or prefetch < 0:
        raise ValueError("Invalid prefetch depth")
    if decoder not in ("gzip", "isal"):
        raise ValueError("Unsupported input decoder")
    source, flips, header, plan = prepare(**request)
    s = int(np.prod(source.shape[:3]))
    d = int(np.prod(plan.field_hz.shape))
    common = d * 48
    per_lane = 128 * (s + d)
    read_buffer = 4 * s * (prefetch + 1) if prefetch else 0
    if common + slots * per_lane + read_buffer > host_limit:
        raise MemoryError("Host allocation budget exceeded")
    t1 = time.monotonic()
    if device is None:
        lanes = [plan.cpu_lane() for _ in range(slots)]
    else:
        if common + slots * per_lane > device_limit:
            raise MemoryError("CUDA allocation budget exceeded")
        lanes = plan.cuda_lanes(slots, source.shape[:3], device)
    source_frames = read_frames(request["in_file"], source, flips, decoder=decoder)
    t2 = time.monotonic()
    with ordered_sink(output, header, pigz=pigz, threads=threads, level=level,
                      verify=verify) as send:
        if prefetch:
            from ..runtime.fanout import share_frames

            def consume(frames):
                return stream_ordered(frames, lanes, send)

            (stats,), readings = share_frames(source_frames, [consume], depth=prefetch)
            stats["input_stream"] = readings
        else:
            stats = stream_ordered(source_frames, lanes, send)
        t3 = time.monotonic()
    end = time.monotonic()
    return dict(total_s=end-t, prepare_s=t1-t, allocate_s=t2-t1, finish_s=end-t3,
                nframes=source.shape[3], backend="cpu" if device is None else "cuda",
                slots=slots, verify=verify, decoder=decoder, prefetch=prefetch,
                pe_axis=plan.pe_axis, readout=plan.readout,
                jacobian=plan.jacobian, **stats)
