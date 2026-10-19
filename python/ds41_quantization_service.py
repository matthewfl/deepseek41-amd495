"""Bounded server-owned CPU quantization jobs and persistent restart cache.

Not a serving precision policy: successfully encoding a record does not certify
its model quality or publish it into a GPU execution epoch.
"""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import operator
import threading
import time
import torch
from ds41_artifacts import ArtifactKey, SidecarStore, canonical
from ds41_quantize import CODEC, ExpertQuantizer


class QuantizationBusy(RuntimeError):
    pass


@dataclass(frozen=True)
class QuantizationResult:
    key: ArtifactKey
    record_id: str
    reused: bool
    payload_bytes: int
    elapsed_seconds: float


@dataclass
class Job:
    cancelled: threading.Event
    charge: int
    future: object = None


class Ticket:
    def __init__(self, future):
        self.future = future
        self.cancelled = threading.Event()

    def cancel(self):
        # One disconnected client cannot cancel a shared deduplicated job.
        self.cancelled.set()

    def result(self, timeout=None):
        if self.cancelled.is_set():
            raise CancelledError()
        result = self.future.result(timeout)
        if self.cancelled.is_set():
            raise CancelledError()
        return result


def tensor_bytes(tensor):
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("CPU contiguous payload required")
    return ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size())


class QuantizationService:
    def __init__(
        self,
        checkpoint,
        root,
        *,
        workers=32,
        max_jobs=2,
        max_live_bytes=192 << 20,
        source_cache_bytes=64 << 20,
        max_store_bytes=8 << 30,
    ):
        if (
            type(workers) is not int
            or not 1 <= workers <= 32
            or max_jobs < 1
            or max_live_bytes < 1
        ):
            raise ValueError("invalid quantization service limits")
        self.checkpoint = checkpoint
        self.store = SidecarStore(root, max_store_bytes=max_store_bytes)
        self.quantizer = ExpertQuantizer()
        self.cpu = checkpoint.store.cache(source_cache_bytes, workers=1)
        self.workers, self.max_jobs, self.max_live_bytes = (
            workers,
            max_jobs,
            max_live_bytes,
        )
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ds41-quantize"
        )
        self.lock = threading.RLock()
        self.jobs = {}
        self.reserved = 0
        self.closed = self.paused = False
        self.completed = self.reused = self.failed = 0

    def _plan(self, key):
        family, layer, expert = key
        layer, expert = operator.index(layer), operator.index(expert)
        if family not in ("main", "mtp") or min(layer, expert) < 0:
            raise ValueError("invalid quantization expert")
        prefix = f'{"layers" if family=="main" else "mtp"}.{layer}.ffn.experts.{expert}'
        shapes = {}
        native_bytes = largest = 0
        for name in ("w1", "w2", "w3"):
            weight = self.checkpoint.info(prefix + "." + name + ".weight")
            scale = self.checkpoint.info(prefix + "." + name + ".scale")
            if (
                weight["dtype"] != "I8"
                or scale["dtype"] != "F8_E8M0"
                or len(weight["shape"]) != 2
            ):
                raise ValueError("quantization requires canonical FP4/E8M0 expert")
            n, k = weight["shape"]
            k *= 2
            if scale["shape"] != [n, k // 32]:
                raise ValueError("invalid source scale layout")
            shapes[name] = (n, k)
            native_bytes += weight["bytes"] + scale["bytes"]
            largest = max(largest, weight["bytes"] + scale["bytes"])
        self.store.shapes_valid(shapes)
        payload = sum(n * (k // 32) * 10 for n, k in shapes.values())
        # Charge source lease, source projection copies, packed tensors, Python
        # bytes, serialization/read copies, worker rows and conservative overhead.
        charge = (
            native_bytes + largest + 5 * payload + self.workers * 8192 * 4 + (4 << 20)
        )
        return (family, layer, expert), shapes, payload, charge

    def request(self, key, *, importance=None):
        key, shapes, payload, charge = self._plan(key)
        with self.lock:
            if self.closed or self.paused:
                raise QuantizationBusy("quantization paused/closed")
            if importance is not None:
                if set(importance) != set(shapes):
                    raise ValueError("three importance vectors required")
                for name, value in importance.items():
                    if (
                        value.device.type != "cpu"
                        or value.dtype != torch.float32
                        or value.shape != (shapes[name][1],)
                        or not torch.isfinite(value).all()
                        or (value < 0).any()
                    ):
                        raise ValueError(
                            "finite nonnegative CPU F32 feature importance required"
                        )
                importance = {
                    n: v.detach().contiguous().clone() for n, v in importance.items()
                }
                calibration = hashlib.sha256(
                    b"".join(
                        n.encode() + tensor_bytes(importance[n])
                        for n in ("w1", "w2", "w3")
                    )
                ).hexdigest()
            else:
                calibration = "none"
            logical = (key, calibration, CODEC)
            if logical in self.jobs:
                return Ticket(self.jobs[logical].future)
            if (
                len(self.jobs) >= self.max_jobs
                or self.reserved + charge > self.max_live_bytes
            ):
                raise QuantizationBusy("quantization job/memory budget exhausted")
            job = Job(threading.Event(), charge)
            self.jobs[logical] = job
            self.reserved += charge
            try:
                job.future = self.executor.submit(
                    self._work, job, key, shapes, payload, importance, calibration
                )
                job.future.add_done_callback(
                    lambda future: self._retire(logical, job, future)
                )
            except BaseException:
                self.jobs.pop(logical, None)
                self.reserved -= charge
                raise
            return Ticket(job.future)

    def _retire(self, logical, job, future):
        with self.lock:
            self.jobs.pop(logical, None)
            self.reserved -= job.charge
            if not future.cancelled() and future.exception() is None:
                self.completed += 1
                self.reused += int(future.result().reused)
            else:
                if not future.cancelled():
                    failure = future.exception()
                    if failure is not None:
                        # Tickets may outlive failed jobs; do not retain large
                        # source/projection tensors through exception frames.
                        failure.__traceback__ = None
                self.failed += 1

    @staticmethod
    def _check(job):
        if job.cancelled.is_set():
            raise CancelledError()

    def _work(self, job, key, shapes, payload, importance, calibration):
        started = time.monotonic()
        pending = source = None
        packed = payloads = previous = weight = scale = wp = sp = part = None
        try:
            self._check(job)
            pending = self.cpu.request(key)
            source = pending.result()
            self._check(job)
            part = source.part("w1", "weight")
            source_hash = part.metadata["sha256"]
            identity = part.metadata["source_identity"]
            part = None
            if identity != self.checkpoint.metadata["source_identity"]:
                raise ValueError("source identity changed")
            artifact_key = ArtifactKey(identity, source_hash, *key, CODEC, calibration)
            previous = self.store.get(artifact_key)
            if previous is not None:
                self._check(job)
                return QuantizationResult(
                    artifact_key,
                    previous.record_id,
                    True,
                    payload,
                    time.monotonic() - started,
                )
            packed = {}
            for name in ("w1", "w2", "w3"):
                self._check(job)
                wp, sp = source.part(name, "weight"), source.part(name, "scale")
                if any(
                    p.metadata["sha256"] != source_hash
                    or p.metadata["source_identity"] != identity
                    for p in (wp, sp)
                ):
                    raise ValueError("inconsistent canonical expert source")
                weight, scale = wp.tensor(), sp.tensor()
                packed[name] = self.quantizer.quantize(
                    weight,
                    scale,
                    importance=None if importance is None else importance[name],
                    workers=self.workers,
                )
                weight = scale = wp = sp = None
            payloads = {name: tensor_bytes(value) for name, value in packed.items()}
            # Serialize publication with pause/close. A completed record is not
            # a GPU policy publication, nor a claim of acceptable model quality.
            with self.lock:
                self._check(job)
                record_id = self.store.put(artifact_key, shapes, payloads)
            return QuantizationResult(
                artifact_key, record_id, False, payload, time.monotonic() - started
            )
        finally:
            packed = payloads = previous = weight = scale = wp = sp = part = None
            importance = None
            if source is not None:
                source.close()
                source = None
            if pending is not None:
                pending.close()
                pending = None

    def pause(self):
        with self.lock:
            self.paused = True
            for job in list(self.jobs.values()):
                job.cancelled.set()
                job.future.cancel()

    def resume(self):
        with self.lock:
            if self.closed:
                raise RuntimeError("quantization service closed")
            self.paused = False

    def stats(self):
        with self.lock:
            return dict(
                pending=len(self.jobs),
                reserved_bytes=self.reserved,
                max_live_bytes=self.max_live_bytes,
                paused=self.paused,
                closed=self.closed,
                completed=self.completed,
                reused=self.reused,
                failed=self.failed,
                source_cache=None if self.closed else self.cpu.stats(),
            )

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.pause()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.cpu.close()
