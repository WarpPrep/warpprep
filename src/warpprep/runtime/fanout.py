"""Bounded read sharing for targets that are already ready on one host."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
import threading
import time


def share_frames(frames, consumers, *, depth=2):
    """Feed immutable frames to each consumer, applying slowest-reader backpressure.

    Consumers must exhaust their iterator and never modify the supplied arrays.
    Exceptions cancel the group. Client code owns output staging and commit.
    """
    consumers = tuple(consumers)
    if not consumers or type(depth) is not int or depth < 1:
        raise ValueError("Expected consumers and a positive queue depth")
    queues = [Queue(depth) for _ in consumers]
    cancelled = threading.Event()
    end = object()

    class Cancelled(Exception):
        pass

    def consume(fn, inbox):
        drained = False

        def source():
            nonlocal drained
            while not cancelled.is_set():
                try:
                    frame = inbox.get(timeout=.1)
                except Empty:
                    continue
                if frame is end:
                    drained = True
                    return
                yield frame
            raise Cancelled()

        try:
            answer = fn(source())
            if not drained:
                raise RuntimeError("A consumer stopped before end of stream")
            return answer
        except BaseException:
            cancelled.set()
            raise

    def put(frame):
        for q in queues:
            while not cancelled.is_set():
                try:
                    q.put(frame, timeout=.1)
                    break
                except Full:
                    continue
            else:
                raise Cancelled()

    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        futures = []
        decoded = blocked = 0.
        count = 0
        try:
            for fn, inbox in zip(consumers, queues):
                futures.append(pool.submit(consume, fn, inbox))
            before = time.monotonic()
            for frame in frames:
                now = time.monotonic()
                decoded += now - before
                view = frame.view()
                view.flags.writeable = False
                put(view)
                count += 1
                before = time.monotonic()
                blocked += before - now
            put(end)
        except Cancelled:
            pass
        except BaseException:
            cancelled.set()
            raise
        answers = []
        for future in futures:
            try:
                answers.append(future.result())
            except Cancelled:
                continue
        if len(answers) != len(consumers):
            raise RuntimeError("Incomplete result group")
    return answers, dict(decoded=count, decode_s=decoded, dispatch_s=blocked, queue_depth=depth)
