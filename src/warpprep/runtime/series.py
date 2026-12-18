"""Local multi-GPU processing. Keep one worker and one active run per device."""
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback


def _worker(index, tasks, results, stop, options, warmup):
    try:
        import cupy as cp
        from ..adapters.series import resample

        cp.cuda.Device(index).use()
        mem = cp.get_default_memory_pool()
        mem.set_limit(size=options.get("device_limit", 6 << 30))
        if warmup is not None:
            warmup(index)
        results.put(("ready", index, os.getpid()))
        while not stop.is_set():
            try:
                item = tasks.get(timeout=.25)
            except queue.Empty:
                continue
            if item is None:
                break
            key, request, path, queued = item
            started = time.monotonic()
            record = resample(request, path, device=index, **options)
            record.update(queued_s=started-queued, started=started, worker_pid=os.getpid(),
                          device=index, end=time.monotonic(), cuda_pool_bytes=mem.total_bytes())
            results.put(("done", key, record))
    except BaseException:
        stop.set()
        results.put(("error", index, traceback.format_exc()))


class SeriesPool:
    """Use inside a guarded main block. Inputs must be trusted, local file paths.

    The caller sets CUDA_VISIBLE_DEVICES. Indices are relative to this set.
    Requests are small transform descriptions. Voxel arrays stay inside workers.
    """

    def __init__(self, devices, *, warmup=None, timeout=1800, **options):
        devices = tuple(devices)
        if not devices or len(set(devices)) != len(devices) or any(
                type(i) is not int or i < 0 for i in devices):
            raise ValueError("Distinct non-negative device indices required")
        if timeout <= 0 or "device" in options:
            raise ValueError("Invalid worker options")
        ctx = mp.get_context("spawn")
        self.timeout = timeout
        self.tasks = ctx.Queue(maxsize=len(devices))
        self.results = ctx.Queue()
        self.stop = ctx.Event()
        self.pids = {}
        self.workers = [ctx.Process(target=_worker, args=(
            i, self.tasks, self.results, self.stop, options, warmup)) for i in devices]

    def _receive(self, kind):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                status, key, value = self.results.get(timeout=.25)
            except queue.Empty:
                if any(p.exitcode is not None for p in self.workers):
                    raise RuntimeError("A series worker stopped unexpectedly")
                continue
            if status == "error":
                raise RuntimeError(f"Worker {key} failed\n{value}")
            if status != kind:
                raise RuntimeError("Worker protocol violation")
            return key, value
        raise TimeoutError("No worker progress within the timeout")

    def __enter__(self):
        try:
            for worker in self.workers:
                worker.start()
            for _ in self.workers:
                key, pid = self._receive("ready")
                self.pids[key] = pid
            return self
        except BaseException:
            self.close()
            raise

    def run(self, jobs):
        """One FIFO batch, in request order on return. Queue delay starts at submission."""
        jobs = list(jobs)
        if not self.pids or self.stop.is_set():
            raise RuntimeError("Inactive pool")
        paths = {Path(p).resolve() for _, p in jobs}
        if len(paths) != len(jobs) or any(p.exists() for p in paths):
            raise FileExistsError("Require distinct, new output paths")
        out = [None]*len(jobs)
        start = time.monotonic()
        sent = count = 0
        try:
            while count < len(jobs):
                while sent < len(jobs) and sent-count < len(self.workers):
                    request, path = jobs[sent]
                    self.tasks.put((sent, request, path, start), timeout=self.timeout)
                    sent += 1
                idx, row = self._receive("done")
                if out[idx] is not None or idx >= sent:
                    raise RuntimeError("Duplicate or unexpected result")
                out[idx] = row
                count += 1
        except BaseException:
            self.stop.set()
            raise
        return out

    def close(self):
        self.stop.set()
        for p in self.workers:
            if p.pid is not None:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=3)
        for q in (self.tasks, self.results):
            q.cancel_join_thread()
            q.close()

    def __exit__(self, *exc):
        self.close()
