"""Request-owned raw Engram row prefetch; workers never touch the GPU.

Native readers keep source validation and own the returned bytes. Foreground
consumption runs the unchanged BF16 decoder. Close drains at most the active
native batch before releasing owners and the embedding's lookup permit.
"""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import threading
import time


class PreparedEngramRows:
    def __init__(self, disk, ids_cpu, valid, charge):
        self.disk, self.ids_cpu, self.valid = disk, ids_cpu, valid
        self.charge = charge
        self.unique_rows = len(valid)
        self.parts = []
        self.future = None
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._in_use = False
        self._closing = self.closed = self.cancelled = False
        self.consumed = 0
        self.wait_seconds = self.read_seconds = 0.0
        self.ready_at_consume = None
        self.error = None

    def start(self, executor):
        self.future = executor.submit(self._read)

    def _read(self):
        began = time.monotonic()
        try:
            for first in range(0, len(self.valid), 65536):
                if self._stop.is_set():
                    raise CancelledError("Engram prefetch cancelled")
                parts = self.disk._read_batched(self.valid[first : first + 65536])
                if self._stop.is_set():
                    raise CancelledError("Engram prefetch cancelled")
                self.parts.append(parts)
        except BaseException as error:
            self.error = repr(error)
            raise
        finally:
            self.read_seconds = time.monotonic() - began

    def matches(self, ids_cpu):
        with self._condition:
            return (
                not self.closed
                and not self._closing
                and self.ids_cpu.dtype == ids_cpu.dtype
                and self.ids_cpu.shape == ids_cpu.shape
                and bool(self.ids_cpu.equal(ids_cpu))
            )

    @contextmanager
    def borrow(self):
        with self._condition:
            if self.closed or self._closing or self._in_use:
                raise RuntimeError("prepared Engram rows unavailable or already active")
            self._in_use = True
            self._borrow_thread = threading.get_ident()
        try:
            self.ready_at_consume = self.future.done()
            began = time.monotonic()
            self.future.result()
            self.wait_seconds += time.monotonic() - began
            yield self.parts
            self.consumed += 1
        finally:
            with self._condition:
                self._in_use = False
                self._borrow_thread = None
                self._condition.notify_all()

    def close(self, *, cancel=False):
        interrupted = None
        with self._condition:
            if self.closed:
                return
            if self._in_use and self._borrow_thread == threading.get_ident():
                raise RuntimeError(
                    "finish consuming prepared Engram rows before closing"
                )
            if self._closing:
                while not self.closed:
                    try:
                        self._condition.wait()
                    except BaseException as error:
                        interrupted = error
                if interrupted is not None:
                    raise interrupted
                return
            self._closing = True
            self.cancelled = cancel
            self._stop.set()
            while self._in_use:
                try:
                    self._condition.wait()
                except BaseException as error:
                    interrupted = error
        try:
            future = self.future
            if future is not None:
                future.cancel()
                while True:
                    try:
                        future.result()
                        break
                    except BaseException as error:
                        if future.done():
                            self.error = repr(error)
                            break
                        # An inference alarm must not release buffers/permits
                        # while a native read is still running. Drain first.
                        interrupted = error
            self.parts.clear()
            self.ids_cpu = None
            self.valid = []
            self.future = None
        finally:
            with self.disk._lock:
                self.disk._prepared.discard(self)
            self.disk._admission.release()
            self.disk = None
            with self._condition:
                self.closed = True
                self._condition.notify_all()
        if interrupted is not None:
            raise interrupted

    def stats(self):
        return dict(
            charge_bytes=self.charge,
            unique_rows=self.unique_rows,
            consumed=self.consumed,
            closed=self.closed,
            cancelled=self.cancelled,
            ready_at_consume=self.ready_at_consume,
            wait_seconds=self.wait_seconds,
            read_seconds=self.read_seconds,
            error=self.error,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class EngramPrefetch:
    """One serialized forward owns bounded reads for its known hash IDs.

    A single reader queue prioritizes the first Engram layer. Jobs use native
    reader parallelism; they never perform GPU conversion from this thread.
    """

    def __init__(self, hasher, disks, *, budget=512 << 20, min_tokens=1024):
        from concurrent.futures import ThreadPoolExecutor
        import operator

        self.budget, self.min_tokens = operator.index(budget), operator.index(
            min_tokens
        )
        if not (1 <= self.budget <= 1 << 30 and self.min_tokens >= 1):
            raise ValueError("invalid Engram prefetch budget/threshold")
        self.disks = dict(disks)
        if set(self.disks) != set(hasher.layout.layer_ids) or any(
            not disk.batched_rows for disk in self.disks.values()
        ):
            raise ValueError("Engram prefetch requires every batched disk embedding")
        self.layers = tuple(hasher.layout.layer_ids)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="engram-prefetch"
        )
        self.owner = threading.get_ident()
        self.allow_admission = True
        self.active = self.closed = False
        self.jobs = []
        self.stack = None
        self.peak_bytes = self.denied = self.calls = 0
        self.last = []
        self.handle = hasher.register_forward_hook(self._on_hash)

    def _check(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Engram prefetch requires its owning submission thread")
        if self.closed:
            raise RuntimeError("Engram prefetch is closed")

    def _on_hash(self, module, inputs, output):
        if not self.active:
            return
        self._check()
        used = 0
        for index, layer in enumerate(self.layers):
            disk = self.disks[layer]
            job = disk.prepare(
                output[:, :, index, :],
                max_bytes=self.budget - used,
                executor=self.executor,
            )
            if job is None:
                self.denied += 1
                continue
            self.jobs.append((layer, job))
            used += job.charge
            self.peak_bytes = max(self.peak_bytes, used)
            self.stack.enter_context(disk.bind_prepared(job))

    @contextmanager
    def scope(self, start_pos, tokens):
        from contextlib import ExitStack

        self._check()
        if self.active:
            raise RuntimeError("nested Engram prefetch scopes are unsupported")
        if start_pos or tokens < self.min_tokens or not self.allow_admission:
            yield
            return
        self.active = True
        self.calls += 1
        self.last = []
        self.jobs = []
        self.stack = ExitStack()
        try:
            yield
        finally:
            failure = None
            try:
                self.stack.close()
            except BaseException as error:
                failure = error
            try:
                for layer, job in self.jobs:
                    try:
                        job.close()
                    except BaseException as error:
                        failure = failure or error
                    self.last.append(dict(layer=layer, **job.stats()))
            finally:
                self.jobs = []
                self.stack = None
                self.active = False
            if failure is not None:
                raise failure

    def set_admission(self, enabled, *, reclaim=False):
        self._check()
        self.allow_admission = bool(enabled)
        # Scope cleanup releases the bounded current forward's required rows.
        # Maintenance runs between forwards, so inactive state holds no payload.

    def stats(self):
        return dict(
            budget_bytes=self.budget,
            min_tokens=self.min_tokens,
            peak_reserved_bytes=self.peak_bytes,
            calls=self.calls,
            denied=self.denied,
            active=self.active,
            allow_admission=self.allow_admission,
            active_charge_bytes=sum(
                job.charge for _, job in self.jobs if not job.closed
            ),
            last=list(self.last),
        )

    def close(self):
        if self.closed:
            return
        self._check()
        if self.active:
            raise RuntimeError(
                "finish the active forward before closing Engram prefetch"
            )
        self.handle.remove()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.closed = True
        self.disks.clear()
