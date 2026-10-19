"""Bounded round-robin inference worker; transport never submits GPU work.

Backend factory, begin, step, release and close run on one owning thread.
A step (including initial prefill) is non-preemptible. Output backpressure skips
that request, and a slow consumer eventually loses its request resources.
"""

from collections import Counter, deque
from dataclasses import dataclass
import queue
import threading
import time
import uuid


class QueueFull(RuntimeError):
    pass


@dataclass(frozen=True)
class Token:
    token_id: int


@dataclass(frozen=True)
class Finished:
    reason: str
    output_tokens: int
    error: str | None = None
    status_code: int = 500


class Request:
    def __init__(self, prompt, max_tokens, output_buffer):
        self.id = "cmpl-" + uuid.uuid4().hex
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.events = queue.Queue(output_buffer)
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.terminal = None
        self.prompt_tokens = None
        self.handle = None
        self.generated = 0
        self.blocked_since = None

    def cancel(self):
        self.cancelled.set()

    def read(self, timeout=0.1):
        """Return a token, None on timeout, or raise StopIteration after drain."""
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            if self.done.is_set():
                # The producer publishes all tokens before setting done.
                try:
                    return self.events.get_nowait()
                except queue.Empty:
                    raise StopIteration
            return None


class Scheduler:
    def __init__(
        self,
        backend_factory,
        *,
        capacity=16,
        max_active=4,
        output_buffer=32,
        slow_client_seconds=30,
    ):
        if min(capacity, max_active, output_buffer) < 1 or slow_client_seconds <= 0:
            raise ValueError("invalid scheduler limits")
        self.factory = backend_factory
        self.capacity = capacity
        self.max_active = max_active
        self.output_buffer = output_buffer
        self.slow_client_seconds = slow_client_seconds
        self._condition = threading.Condition()
        self._pending = deque()
        self._admitted = 0
        self._finished = Counter()
        self._backend_metrics = None
        self._stopping = False
        self._startup_error = None
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ds41-model-owner")
        self.thread.start()

    def wait_ready(self, timeout=None):
        if not self.ready.wait(timeout):
            raise TimeoutError("model is still loading")
        if self._startup_error is not None:
            raise RuntimeError("model worker failed") from self._startup_error

    def submit(self, prompt, *, max_tokens):
        if (
            not isinstance(prompt, str)
            or not prompt
            or type(max_tokens) is not int
            or max_tokens < 1
        ):
            raise ValueError("nonempty prompt and positive integer max_tokens required")
        with self._condition:
            if self._stopping or self.stopped.is_set():
                raise RuntimeError("scheduler is stopped")
            if self._admitted >= self.capacity:
                raise QueueFull("inference request queue is full")
            request = Request(prompt, max_tokens, self.output_buffer)
            self._pending.append(request)
            self._admitted += 1
            self._condition.notify()
            return request

    def stats(self):
        with self._condition:
            return dict(
                admitted=self._admitted,
                queued=len(self._pending),
                capacity=self.capacity,
                max_active=self.max_active,
                finished=dict(self._finished),
                backend=self._backend_metrics,
                stopping=self._stopping,
                stopped=self.stopped.is_set(),
            )

    def close(self, timeout=None):
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise TimeoutError("model worker is draining in-flight work")

    def _finish(self, backend, request, reason, error=None, status_code=500):
        try:
            if request.handle is not None:
                backend.release(request.handle)
        except Exception as exc:
            reason, error = "error", f"request cleanup failed: {exc}"
            status_code = 500
        request.handle = None
        request.terminal = Finished(reason, request.generated, error, status_code)
        with self._condition:
            self._admitted -= 1
            self._finished[reason] += 1
        request.done.set()

    def _run(self):
        backend = None
        active = deque()
        request = None
        try:
            backend = self.factory()
            self.ready.set()
            while True:
                if hasattr(backend, "maintenance"):
                    info = backend.maintenance()
                    with self._condition:
                        self._backend_metrics = info
                with self._condition:
                    remaining = deque()
                    while self._pending:
                        queued = self._pending.popleft()
                        if queued.cancelled.is_set():
                            self._finish(backend, queued, "cancelled")
                        else:
                            remaining.append(queued)
                    self._pending = remaining
                    while self._pending and len(active) < self.max_active:
                        active.append(self._pending.popleft())
                    if self._stopping:
                        for request in active:
                            request.cancel()
                        while self._pending:
                            active.append(self._pending.popleft())
                            active[-1].cancel()
                    if not active and self._stopping:
                        break
                    idle = not active
                # Optional bounded maintenance runs on the GPU owner, outside
                # the admission lock. Arriving requests wait at most one step.
                if hasattr(backend, "background"):
                    backend.background(idle=idle)
                if idle:
                    with self._condition:
                        if not self._pending and not self._stopping:
                            self._condition.wait(0.05)
                    continue
                request = active.popleft()
                if request.cancelled.is_set():
                    self._finish(backend, request, "cancelled")
                    continue
                if request.events.full():
                    now = time.monotonic()
                    if request.blocked_since is None:
                        request.blocked_since = now
                    if now - request.blocked_since >= self.slow_client_seconds:
                        self._finish(backend, request, "slow_consumer")
                    else:
                        active.append(request)
                        # Yield the CPU when every stream is backpressured.
                        with self._condition:
                            self._condition.wait(0.001)
                    continue
                request.blocked_since = None
                try:
                    if request.handle is None:
                        request.handle, request.prompt_tokens = backend.begin(
                            request.prompt, request.max_tokens
                        )
                    token_id, eos = backend.step(request.handle)
                    request.generated += 1
                    request.events.put_nowait(Token(int(token_id)))
                    if request.cancelled.is_set():
                        self._finish(backend, request, "cancelled")
                    elif eos:
                        self._finish(backend, request, "stop")
                    elif request.generated >= request.max_tokens:
                        self._finish(backend, request, "length")
                    else:
                        active.append(request)
                except Exception as exc:
                    self._finish(
                        backend,
                        request,
                        "error",
                        str(exc),
                        getattr(exc, "status_code", 500),
                    )
        except BaseException as exc:
            self._startup_error = exc
            with self._condition:
                self._stopping = True
                active.extend(self._pending)
                self._pending.clear()
            if (
                request is not None
                and not request.done.is_set()
                and request not in active
            ):
                active.append(request)
            for request in active:
                if not request.done.is_set():
                    self._finish(backend, request, "error", str(exc))
        finally:
            try:
                if backend is not None:
                    backend.close()
            finally:
                self.ready.set()
                self.stopped.set()
