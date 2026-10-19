"""Owner-thread idle quantization/calibration; never publishes precision changes."""

import time
import math
import json
import os
from pathlib import Path
import tempfile
from collections import deque
from bisect import bisect_right
from ds41_expert_versions import ExpertVersion
from ds41_artifacts import ArtifactKey


class IdleCalibration:
    def __init__(
        self,
        calibration,
        manifest,
        *,
        grace_seconds=2,
        retry_seconds=300,
        clock=time.monotonic,
        report_path=None,
        on_evaluation=None,
    ):
        if (
            not all(math.isfinite(v) for v in (grace_seconds, retry_seconds))
            or grace_seconds < 0
            or retry_seconds <= 0
        ):
            raise ValueError("invalid idle timing limits")
        self.calibration = calibration
        if on_evaluation is not None and not callable(on_evaluation):
            raise ValueError("evaluation callback must be callable")
        self.on_evaluation = on_evaluation
        self.manifest = manifest
        self.service = calibration.service
        self.samples = calibration.samples
        self.clock = clock
        self.grace, self.retry = grace_seconds, retry_seconds
        self.last_foreground = clock()
        self.attempted = {}
        self.next_scan = 0
        self.scan_after = None
        self.ticket = None
        self.key = None
        self.assigned = None
        self.report_path = None if report_path is None else Path(report_path)
        self.latest_evaluation = None
        self.evaluations = deque(maxlen=16)
        self.quality_observations = {}
        self.last = dict(status="waiting")
        self.errors = self.steps = 0

    def _record_evaluation(self, report):
        def safe(value):
            if isinstance(value, float) and not math.isfinite(value):
                return repr(value)
            if isinstance(value, dict):
                return {key: safe(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [safe(item) for item in value]
            return value

        self.latest_evaluation = safe(report)
        report_key = report.get("key")
        if (
            isinstance(report_key, (list, tuple))
            and len(report_key) == 3
            and report_key[0] == "main"
            and type(report_key[1]) is int
            and 0 <= report_key[1] < 40
            and type(report_key[2]) is int
            and 0 <= report_key[2] < 384
        ):
            self.quality_observations.pop(tuple(report_key), None)
        observations = []
        for label in ("baseline", "candidate"):
            if report.get("coverage_reason") is not None:
                break
            try:
                raw = report[label]
                version = ExpertVersion(
                    tuple(raw["key"]), ArtifactKey(**raw["artifact"]), raw["record_id"]
                )
                values = report[label + "_nmse"]
                errors = [values[name] for name in ("all", "older", "recent")]
                if any(
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                    for value in errors
                ):
                    continue
                error = max(errors)
                if (
                    version.key != tuple(report["key"])
                    or type(error) not in (int, float)
                    or not math.isfinite(error)
                    or error < 0
                ):
                    continue
                observations.append((version, error))
            except (KeyError, TypeError, ValueError):
                continue
        if observations:
            key = observations[0][0].key
            if key[0] == "main" and 0 <= key[1] < 40 and 0 <= key[2] < 384:
                self.quality_observations[key] = (self.clock(), observations)
        self.evaluations.append(
            {
                key: self.latest_evaluation.get(key)
                for key in (
                    "key",
                    "decision",
                    "baseline_nmse",
                    "candidate_nmse",
                    "elapsed_seconds",
                )
            }
        )
        if self.report_path is None:
            return
        key = self.latest_evaluation.get("key")
        if key is not None:
            if (
                not isinstance(key, list)
                or len(key) != 3
                or key[0] != "main"
                or type(key[1]) is not int
                or not 0 <= key[1] < 40
                or type(key[2]) is not int
                or not 0 <= key[2] < 384
            ):
                raise ValueError("invalid idle evaluation expert key")
            # One latest report per expert, bounded by the main-model universe.
            # These are local observations, never serving authorization. Retain
            # immutable candidate/source identity in the report for later checks.
            path = (
                self.report_path.parent
                / "idle-evaluations"
                / f"main-{key[1]}-{key[2]}.json"
            )
            self._persist_evaluation(path, self.latest_evaluation)
        self._persist_evaluation(self.report_path, self.latest_evaluation)

    @staticmethod
    def _persist_evaluation(path, report):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=path.parent,
                prefix=".idle-evaluation-",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(
                    report,
                    handle,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _cancel(self):
        self.calibration.cancel()
        if self.ticket is not None:
            self.ticket.cancel()
        self.ticket = None
        self.key = None
        self.assigned = None
        self.service.pause()

    def estimated_error(self, version):
        """Advisory upgrade priority, never lower-tier publication approval."""
        if not isinstance(version, ExpertVersion):
            raise ValueError("immutable expert version required")
        observed = self.quality_observations.get(version.key)
        if observed is None:
            return None
        timestamp, values = observed
        age = self.clock() - timestamp
        if not 0 <= age <= getattr(self.calibration.limits, "max_age_seconds", 86400):
            return None
        return next(
            (error for candidate, error in values if candidate == version), None
        )

    def tick(self, *, idle, allow_background):
        now = self.clock()
        if not idle or not allow_background or self.samples.paused:
            self._cancel()
            self.last_foreground = now
            self.last = dict(
                status="paused", reason="foreground" if not idle else "pressure"
            )
            return self.last
        if now - self.last_foreground < self.grace:
            return self.last
        try:
            self.service.resume()
            if self.calibration.job is not None:
                self.steps += 1
                self.last = self.calibration.step()
                if self.last.get("status") == "evaluated":
                    self._record_evaluation(self.last)
                    self.last = self.latest_evaluation
                    if self.on_evaluation is not None:
                        self.on_evaluation(self.last)
                    retire = getattr(self.samples, "retire_focus", None)
                    if retire is not None and self.last.get("key") is not None:
                        retire(self.last["key"])
                return self.last
            if self.ticket is not None:
                if not self.ticket.future.done():
                    self.last = dict(
                        status="working", phase="initial_quantization", key=self.key
                    )
                    return self.last
                result = self.ticket.result()
                self.ticket = None
                baseline = ExpertVersion(self.key, result.key, result.record_id)
                self.key = None
                self.calibration.begin(baseline, assigned=self.assigned)
                self.assigned = None
                self.last = dict(status="working", phase="calibration_started")
                return self.last
            if now < self.next_scan:
                return self.last
            self.next_scan = now + 5
            # Only keys that have actual captured samples are considered. The
            # main model has a fixed bounded expert universe.
            with self.samples.lock:
                keys = sorted(
                    {
                        key
                        for key, _ in self.samples.buckets
                        if key[0] == "main" and 0 <= key[1] < 40 and 0 <= key[2] < 384
                    }
                )
            snapshot = self.manifest.snapshot()
            # Slow jobs can outlast the retry interval. Starting from the
            # lowest key on every scan would then repeatedly revisit early
            # layers and starve later experts. Resume after the last selection,
            # including when its samples have since been evicted.
            if self.scan_after is not None:
                start = bisect_right(keys, self.scan_after)
                keys = keys[start:] + keys[:start]
            for key in keys:
                if now - self.attempted.get(key, float("-inf")) < self.retry:
                    continue
                training = self.samples.samples(key, "training")
                validation = self.samples.samples(key, "validation")
                if self.calibration.limits.coverage(key, training, validation):
                    continue
                self.attempted[key] = now
                self.scan_after = key
                baseline = snapshot.version(key)
                if baseline.artifact is None:
                    self.ticket = self.service.request(key)
                    self.key = key
                    self.assigned = baseline
                    self.last = dict(
                        status="working", phase="initial_quantization", key=key
                    )
                else:
                    self.calibration.begin(baseline)
                    self.last = dict(
                        status="working", phase="calibration_started", key=key
                    )
                return self.last
            self.last = dict(status="idle", reason="no_eligible_samples")
            return self.last
        except Exception as exc:
            self.errors += 1
            self._cancel()
            self.last = dict(status="error", error=type(exc).__name__)
            return self.last

    def close(self):
        self._cancel()

    def stats(self):
        return dict(
            last=self.last,
            errors=self.errors,
            calibration_ticks=self.steps,
            attempted_experts=len(self.attempted),
            scan_after=self.scan_after,
            latest_evaluation=self.latest_evaluation,
            recent_evaluations=list(self.evaluations),
            quality_observed_experts=len(self.quality_observations),
            publication_authorized=False,
        )
