"""Track background work and request cancellation during application shutdown."""

from concurrent.futures import CancelledError, ThreadPoolExecutor


def check_cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


class TaskRegistry:
    """A registry used by the UI thread. Workers only complete their futures."""

    def __init__(self):
        self._tasks = {}

    def register(self, future, name, cancel):
        self._prune()
        self._tasks[future] = (name, cancel)

    def _prune(self):
        self._tasks = {future: task for future, task in self._tasks.items() if not future.done()}

    def active_names(self):
        self._prune()
        return tuple(dict.fromkeys(name for name, _ in self._tasks.values() if name))

    def has_work(self):
        self._prune()
        return bool(self._tasks)

    def request_stop(self):
        self._prune()
        for future, (_, cancel) in self._tasks.items():
            if cancel is not None:
                cancel()
            else:
                future.cancel()


class TaskExecutor(ThreadPoolExecutor):
    """A page's serial worker, optionally registered with the application."""

    def __init__(self, name, tasks=None, *, cancel=None, thread_name_prefix=""):
        super().__init__(max_workers=1, thread_name_prefix=thread_name_prefix)
        self._tasks = tasks
        self._task_name = name
        self._request_cancel = cancel

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        if self._tasks is not None:
            self._tasks.register(future, self._task_name, self._request_cancel)
        return future
