"""Each in-flight frame owns a distinct lane until its write has completed."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


def stream_ordered(frames, lanes, send):
    if not lanes:
        raise ValueError("At least one lane is required")
    rows = []
    pending = deque()

    def drain():
        i, ticket = pending.popleft()
        start = time.monotonic()
        output, timing = ticket.result()
        ready = time.monotonic()
        send(i, output)
        rows.append(dict(frame=i, wait=ready-start, write=time.monotonic()-ready, **timing))

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        try:
            for i, frame in enumerate(frames):
                if len(pending) == len(lanes):
                    drain()
                pending.append((i, pool.submit(lanes[i % len(lanes)], i, frame)))
            tail = time.monotonic()
            while pending:
                drain()
        except BaseException:
            for _, ticket in pending:
                ticket.cancel()
            raise
    stop = time.monotonic()
    return dict(series_s=stop-start, tail_s=stop-tail, frames=rows)
