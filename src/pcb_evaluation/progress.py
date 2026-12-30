"""Process records in order and report completed work."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from itertools import islice

from .tasks import check_cancelled


DEFAULT_DATA_WORKERS = 4
MAX_DATA_WORKERS = 32


@contextmanager
def data_worker_map(workers, *, cancel=None, ordered=True):
    """Keep a bounded queue and finish workers before the caller cleans up files."""
    if not isinstance(workers, int) or not 1 <= workers <= MAX_DATA_WORKERS:
        raise ValueError(f"处理线程数必须在 1 到 {MAX_DATA_WORKERS} 之间。")
    if workers == 1:
        def serial(function, items):
            for item in items:
                check_cancelled(cancel)
                result = function(item)
                check_cancelled(cancel)
                yield result

        yield serial
        return

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dataset-worker")

    def submit(function, items):
        for item in items:
            check_cancelled(cancel)
            yield pool.submit(function, item)

    def in_order(function, items):
        remaining = submit(function, items)
        pending = deque(islice(remaining, workers * 2))
        while pending:
            check_cancelled(cancel)
            result = pending.popleft().result()
            check_cancelled(cancel)
            yield result
            pending.extend(islice(remaining, 1))

    def as_finished(function, items):
        remaining = submit(function, items)
        pending = set(islice(remaining, workers))
        while pending:
            check_cancelled(cancel)
            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                check_cancelled(cancel)
                yield future.result()
                pending.update(islice(remaining, 1))

    try:
        yield in_order if ordered else as_finished
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def measured(items, report=None, *, offset=0, total=None, stride=None):
    if report is None:
        yield from items
        return
    if total is None:
        total = len(items)
    if stride is None:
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
