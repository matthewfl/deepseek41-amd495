"""Bounded background version staging and owner-boundary publication.

Preparation pins both old and new allocations against one GPU budget. A staged
version is never visible merely because its load completed. Quality approval
and transition selection belong to the caller's policy.
"""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
import threading
import math
import time
import torch
from ds41_expert_versions import ExpertVersion


@dataclass
class Transition:
    previous: ExpertVersion
    target: ExpertVersion
    old_lease: object
    cancelled: threading.Event
    future: object = None
    deadline: float | None = None


class VersionTransitions:
    def __init__(self, pool, manifest, *, max_pending=2):
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("positive transition limit required")
        self.pool, self.manifest, self.max_pending = pool, manifest, max_pending
        self.lock = threading.RLock()
        self.pending = {}
        self.pause_reasons = set()
        self.closed = False
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ds41-promotion"
        )
        self.published = self.failed = self.cancelled = 0

    @property
    def paused(self):
        with self.lock:
            return bool(self.pause_reasons)

    def stage(self, target, *, require_resident=False, expected=None, deadline=None):
        if not isinstance(target, ExpertVersion):
            raise ValueError("expert version required")
        if expected is not None and (
            not isinstance(expected, ExpertVersion) or expected.key != target.key
        ):
            raise ValueError("matching expected expert version required")
        if deadline is not None and (
            not math.isfinite(deadline) or deadline <= time.monotonic()
        ):
            raise ValueError("future finite transition deadline required")
        with self.lock:
            if self.closed or self.paused:
                raise RuntimeError("version staging paused/closed")
            previous = self.manifest.snapshot().version(target.key)
            if expected is not None and previous != expected:
                return None
            if target.key in self.pending:
                pending = self.pending[target.key]
                if pending.target == target:
                    if expected is not None and pending.previous != expected:
                        return None
                    # Deduplication cannot discard a caller's stricter evidence
                    # expiry, or loosen an expiry already attached to the job.
                    if deadline is not None:
                        pending.deadline = (
                            deadline
                            if pending.deadline is None
                            else min(deadline, pending.deadline)
                        )
                    return pending
                raise RuntimeError("another transition for expert is pending")
            if previous == target:
                return None
            if len(self.pending) >= self.max_pending:
                raise RuntimeError("transition queue full")
            # Covered inference never demand-loads an old tier on the owner.
            # New target IO remains confined to _prepare background worker.
            coverage = getattr(self.pool, "coverage", None)
            require_resident = require_resident or bool(
                coverage is not None and coverage.baselines
            )
            old = (
                self.pool.acquire_resident_version(previous)
                if require_resident
                else self.pool.acquire_version(previous)
            )
            if old is None:
                return None
            job = Transition(
                previous, target, old, threading.Event(), deadline=deadline
            )
            self.pending[target.key] = job
            try:
                job.future = self.executor.submit(self._prepare, job)
            except BaseException:
                del self.pending[target.key]
                old.close()
                raise
            return job

    def _prepare(self, job):
        lease = None
        try:
            if job.cancelled.is_set():
                raise CancelledError()
            with torch.cuda.device(self.pool.device):
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    lease = self.pool.acquire_version(job.target)
                # Explicit transfer completion before owner-thread publication.
                stream.synchronize()
            if job.cancelled.is_set():
                raise CancelledError()
            result, lease = lease, None
            return result
        finally:
            if lease is not None:
                lease.close()

    def poll(self):
        """Call at an allowed precision boundary, never during verification."""
        results = []
        with self.lock:
            for key, job in list(self.pending.items()):
                if not job.future.done():
                    continue
                lease = None
                try:
                    lease = job.future.result()
                    if job.cancelled.is_set():
                        raise CancelledError()
                    if job.deadline is not None and time.monotonic() >= job.deadline:
                        self.cancelled += 1
                        results.append(dict(key=key, status="expired"))
                        continue
                    accepted = self.manifest.publish(job.target, expected=job.previous)
                    status = "published" if accepted else "stale"
                    self.published += int(accepted)
                    self.failed += int(not accepted)
                    results.append(
                        dict(
                            key=key,
                            status=status,
                            tier=job.target.tier,
                            epoch=self.manifest.snapshot().epoch,
                        )
                    )
                except CancelledError:
                    self.cancelled += 1
                    results.append(dict(key=key, status="cancelled"))
                except Exception as exc:
                    self.failed += 1
                    results.append(dict(key=key, status="failed", error=str(exc)))
                    exc.__traceback__ = None
                finally:
                    if lease is not None:
                        lease.close()
                    job.old_lease.close()
                    job.old_lease = None
                    del self.pending[key]
        return results

    def stats(self):
        with self.lock:
            return dict(
                pending=len(self.pending),
                max_pending=self.max_pending,
                published=self.published,
                failed=self.failed,
                cancelled=self.cancelled,
                paused=self.paused,
                pause_reasons=sorted(self.pause_reasons),
                closed=self.closed,
                jobs=[
                    dict(
                        key=key,
                        previous_record=job.previous.record_id,
                        target_record=job.target.record_id,
                        previous_tier=job.previous.tier,
                        target_tier=job.target.tier,
                        ready=job.future.done(),
                        deadline=job.deadline,
                    )
                    for key, job in self.pending.items()
                ],
            )

    def pause(self, *, reason="manual"):
        with self.lock:
            self.pause_reasons.add(reason)
            for job in self.pending.values():
                job.cancelled.set()
                job.future.cancel()
        return self.poll()

    def resume(self, *, reason="manual"):
        with self.lock:
            if self.closed:
                raise RuntimeError("version staging closed")
            self.pause_reasons.discard(reason)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.pause()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.poll()
