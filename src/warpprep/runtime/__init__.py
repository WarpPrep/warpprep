"""Bounded submission for runs. Each worker owns the lifetime of its job."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore


class Runtime:
    def __init__(self, *, workers=1, max_pending=2):
        if not 1 <= workers <= max_pending:
            raise ValueError("Require 1 <= workers <= max_pending")
        self._slots = BoundedSemaphore(max_pending)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="warpprep")

    def submit(self, operation, /, *args, **kwargs):
        """Apply backpressure until a slot is free. Re-raise errors on Future.result()."""
        self._slots.acquire()
        try:
            future = self._pool.submit(operation, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._pool.shutdown(wait=True, cancel_futures=exc_type is not None)
