"""Process records in order and report completed work."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice


DEFAULT_DATA_WORKERS = 4
MAX_DATA_WORKERS = 32


@contextmanager
def data_worker_map(workers):
    """Keep a bounded queue and finish workers before the caller cleans up files."""
    if not isinstance(workers, int) or not 1 <= workers <= MAX_DATA_WORKERS:
        raise ValueError(f"处理线程数必须在 1 到 {MAX_DATA_WORKERS} 之间。")
    if workers == 1:
        yield map
        return

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dataset-worker")

    def process(function, items):
        remaining = iter(items)
        pending = deque(pool.submit(function, item) for item in islice(remaining, workers * 2))
        for item in remaining:
            yield pending.popleft().result()
            pending.append(pool.submit(function, item))
        while pending:
            yield pending.popleft().result()

    try:
        yield process
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def measured(items, report=None, *, offset=0, total=None):
    if report is None:
        yield from items
        return
    if total is None:
        total = len(items)
    stride = max(1, total // 100)
    completed = offset
    last_report = completed
    report(completed, total)
    for item in items:
        yield item
        completed += 1
        if completed - last_report >= stride:
            report(completed, total)
            last_report = completed
    if completed != last_report:
        report(completed, total)
