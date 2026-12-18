"""Sample each source frame once after composing the target, rigid and PE maps."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass
class PullSeries:
    coordinates: np.ndarray
    poses: np.ndarray
    field_hz: np.ndarray
    pe_axis: int = 0
    readout: float = 0.
    jacobian: bool = False
    order: int = 3
    mode: str = "grid-constant"

    def __post_init__(self):
        self.coordinates = np.ascontiguousarray(self.coordinates, dtype=np.float64)
        self.poses = np.ascontiguousarray(self.poses, dtype=np.float64)
        self.field_hz = np.ascontiguousarray(self.field_hz, dtype=np.float32)
        c, p, f = self.coordinates, self.poses, self.field_hz
        if c.ndim != 4 or c.shape[0] != 3 or c.shape[1:] != f.shape:
            raise ValueError("Target coordinates and field must share a 3D grid")
        if (p.ndim != 3 or p.shape[1:] != (4, 4) or len(p) < 1
                or not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)):
            raise ValueError("Invalid time-indexed pull maps")
        if self.pe_axis not in (0, 1, 2) or not np.isfinite(self.readout):
            raise ValueError("Invalid phase encoding")
        if not all(np.isfinite(x).all() for x in (c, p, f)):
            raise ValueError("Nonfinite mapping")
        if self.order not in (1, 3) or self.mode not in ("constant", "grid-constant"):
            raise ValueError("Unsupported interpolation")

    def _compose(self, xp, coords, poses, shift, index):
        m = poses[index]
        x, y, z = coords
        out = xp.stack([m[k, 0]*x + m[k, 1]*y + m[k, 2]*z + m[k, 3] for k in range(3)])
        out[self.pe_axis] += shift
        return out

    def cpu_lane(self):
        shift = self.field_hz * self.readout
        correction = 1 + np.gradient(shift, axis=self.pe_axis) if self.jacobian else None

        def run(i, source):
            start = time.monotonic()
            if not np.isfinite(source).all():
                raise ValueError("Nonfinite volume")
            points = self._compose(np, self.coordinates, self.poses, shift, i)
            frame = map_coordinates(source, points, order=self.order, mode=self.mode,
                                    prefilter=self.order == 3, output=np.float32)
            if correction is not None:
                frame *= correction
            return frame, dict(compute=time.monotonic()-start)
        return run

    def cuda_lanes(self, count, source_shape, device=0):
        import cupy as cp
        from cupyx.scipy.ndimage import map_coordinates as sample

        def pinned(shape):
            memory = cp.cuda.alloc_pinned_memory(int(np.prod(shape))*4)
            return np.ndarray(shape, dtype=np.float32, order="F", buffer=memory)

        def lane():
            stream = cp.cuda.Stream(non_blocking=True)
            cpu_in, cpu_out = pinned(source_shape), pinned(self.field_hz.shape)
            gpu_in = cp.empty(source_shape, dtype=cp.float32, order="F")
            a, b, c, d = [cp.cuda.Event() for _ in range(4)]

            def run(i, source):
                start = time.monotonic()
                if source.shape != source_shape or not np.isfinite(source).all():
                    raise ValueError("Invalid source")
                np.copyto(cpu_in, source)
                with cp.cuda.Device(device), stream:
                    a.record()
                    gpu_in.set(cpu_in, stream=stream)
                    b.record()
                    points = self._compose(cp, coords, poses, shift, i)
                    image = sample(gpu_in.astype(cp.float64), points, order=self.order,
                                   output=cp.float32, mode=self.mode, prefilter=self.order == 3)
                    if correction is not None:
                        image *= correction
                    c.record()
                    image.get(stream=stream, out=cpu_out, blocking=False)
                    d.record()
                    d.synchronize()
                    times = [cp.cuda.get_elapsed_time(u, v)*.001 for u, v in ((a,b),(b,c),(c,d))]
                return cpu_out, dict(upload=times[0], kernel=times[1], download=times[2],
                                     compute=time.monotonic()-start)
            return run

        if count < 1:
            raise ValueError("At least one stream required")
        with cp.cuda.Device(device):
            coords, poses = cp.asarray(self.coordinates), cp.asarray(self.poses)
            shift = cp.asarray(self.field_hz) * self.readout
            correction = 1 + cp.gradient(shift, axis=self.pe_axis) if self.jacobian else None
            lanes = [lane() for _ in range(count)]
            cp.cuda.get_current_stream().synchronize()
        return lanes
