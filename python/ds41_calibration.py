"""Bounded owner-thread calibration steps with asynchronous CPU quantization.

Training inputs determine importance; held-out inputs only score the candidate.
This produces local evidence and never publishes serving precision by itself.
"""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time
import torch
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion, expert_key
from ds41_quality import tensor_metrics


class ExpertCalibration:
    def __init__(
        self,
        pool,
        service,
        samples,
        *,
        limits=None,
        chunk_rows=4,
        max_snapshot_bytes=16 << 20,
    ):
        if (
            type(chunk_rows) is not int
            or not 1 <= chunk_rows <= 16
            or max_snapshot_bytes < 1
        ):
            raise ValueError("invalid calibration working limits")
        self.pool, self.service, self.samples = pool, service, samples
        self.limits = limits or CalibrationLimits()
        self.chunk_rows, self.max_snapshot_bytes = chunk_rows, max_snapshot_bytes
        self.job = None
        self.last_report = None

    def begin(self, baseline, *, assigned=None):
        if self.job is not None:
            raise RuntimeError("calibration already active")
        if not isinstance(baseline, ExpertVersion) or baseline.artifact is None:
            raise ValueError("explicit compact baseline required")
        key = expert_key(baseline.key)
        assigned = baseline if assigned is None else assigned
        if not isinstance(assigned, ExpertVersion) or assigned.key != key:
            raise ValueError("matching assigned expert version required")
        if assigned.artifact is not None and assigned != baseline:
            raise ValueError("compact calibration must use its assigned baseline")
        training = self.samples.samples(key, "training")
        validation = self.samples.samples(key, "validation")
        reason = self.limits.coverage(key, training, validation)
        if reason:
            self.last_report = dict(
                status="skipped",
                reason=reason,
                key=key,
                training=len(training),
                validation=len(validation),
            )
            return False
        validation = tuple(sorted(validation, key=lambda s: s.captured_at))
        width = training[0].width
        charge = (
            sum(s.charge for s in (*training, *validation))
            + len(validation) * width * 4 * 6
            + len(training) * width * 4
            + (8 << 20)
        )
        if charge > self.max_snapshot_bytes:
            self.last_report = dict(
                status="skipped", reason="snapshot_budget", key=key, charge=charge
            )
            return False
        self.job = dict(
            key=key,
            baseline=baseline,
            assigned=assigned,
            training=training,
            validation=validation,
            phase="importance",
            offset=0,
            charge=charge,
            importance_input=None,
            importance_hidden=None,
            reference=[],
            baseline_output=[],
            candidate_output=[],
            ticket=None,
            candidate=None,
            started=time.monotonic(),
            gpu_steps=0,
        )
        return True

    @staticmethod
    def _batch(rows, device):
        x = torch.stack(
            [torch.frombuffer(bytearray(s.values), dtype=torch.bfloat16) for s in rows]
        ).to(device)
        routing = torch.tensor(
            [[s.routing] for s in rows], dtype=torch.float32, device=device
        )
        return x, routing

    def _activation_values(self, value):
        quantized, scales = self.pool.ops.quantize(value)
        scale = torch.ldexp(
            torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
        )
        return quantized.float() * scale.repeat_interleave(32, -1)

    @torch.inference_mode()
    def step(self):
        if self.job is None:
            return self.last_report
        job = self.job
        try:
            if job["phase"] == "quantizing":
                ticket = job["ticket"]
                if not ticket.future.done():
                    return dict(status="working", phase="quantizing")
                result = ticket.result()
                job["candidate"] = ExpertVersion(
                    job["key"], result.key, result.record_id
                )
                job["phase"], job["offset"] = "reference", 0
            if job["phase"] in ("importance", "reference", "baseline", "candidate"):
                phase = job["phase"]
                rows = job["training"] if phase == "importance" else job["validation"]
                begin = job["offset"]
                chunk = rows[begin : begin + self.chunk_rows]
                device = f"cuda:{self.pool.device}"
                x, routing = self._batch(chunk, device)
                version = (
                    ExpertVersion(job["key"])
                    if phase in ("importance", "reference")
                    else job[phase]
                )
                with self.pool.acquire_version(
                    version, wait_for_inflight=True
                ) as lease:
                    if phase == "importance":
                        hidden = lease.calibration_hidden(x, routing)
                        # Router-weighted input importance; down inputs already
                        # include routing before their native activation quantizer.
                        imp = (
                            (self._activation_values(x).square() * routing.square())
                            .sum(0)
                            .cpu()
                        )
                        mid = self._activation_values(hidden).square().sum(0).cpu()
                        job["importance_input"] = (
                            imp
                            if job["importance_input"] is None
                            else job["importance_input"] + imp
                        )
                        job["importance_hidden"] = (
                            mid
                            if job["importance_hidden"] is None
                            else job["importance_hidden"] + mid
                        )
                    else:
                        output = lease.execute(x, routing).float().cpu()
                        job[
                            "reference" if phase == "reference" else phase + "_output"
                        ].append(output)
                job["gpu_steps"] += 1
                job["offset"] += len(chunk)
                if job["offset"] == len(rows):
                    if phase == "importance":
                        importance = dict(
                            w1=job["importance_input"] / len(rows),
                            w3=job["importance_input"] / len(rows),
                            w2=job["importance_hidden"] / len(rows),
                        )
                        job["ticket"] = self.service.request(
                            job["key"], importance=importance
                        )
                        job["phase"] = "quantizing"
                    elif phase == "reference":
                        job["phase"], job["offset"] = "baseline", 0
                    elif phase == "baseline":
                        job["phase"], job["offset"] = "candidate", 0
                    else:
                        return self._finish()
            return dict(
                status="working", phase=job["phase"], gpu_steps=job["gpu_steps"]
            )
        except BaseException:
            self.cancel()
            raise

    def _finish(self):
        job = self.job
        completed_at = time.monotonic()
        # Quantization and bounded GPU steps may outlast sample validity. The
        # immutable snapshot must still qualify when its evidence is produced.
        coverage_reason = self.limits.coverage(
            job["key"], job["training"], job["validation"], now=completed_at
        )
        reference = torch.cat(job["reference"])
        baseline = torch.cat(job["baseline_output"])
        candidate = torch.cat(job["candidate_output"])
        half = len(job["validation"]) // 2

        def errors(output):
            return dict(
                all=tensor_metrics(reference, output)["nmse"],
                older=tensor_metrics(reference[:half], output[:half])["nmse"],
                recent=tensor_metrics(reference[half:], output[half:])["nmse"],
            )

        before, after = errors(baseline), errors(candidate)
        verdict = (
            "reject_" + coverage_reason
            if coverage_reason is not None
            else self.limits.decide(before, after)
        )

        def signature(rows):
            # Retain hashes/provenance, not raw sample values in the report.
            return hashlib.sha256(
                b"".join(
                    s.values
                    + repr(
                        (s.request_hash, s.position, s.routing, s.precision_epoch)
                    ).encode()
                    for s in rows
                )
            ).hexdigest()

        self.last_report = dict(
            status="evaluated",
            decision=verdict,
            coverage_reason=coverage_reason,
            assigned=asdict(job.get("assigned", job["baseline"])),
            initial_choice=(
                self.limits.initial_choice(before, after)
                if coverage_reason is None
                and job.get("assigned", job["baseline"]).artifact is None
                else None
            ),
            key=job["key"],
            baseline=asdict(job["baseline"]),
            candidate=asdict(job["candidate"]),
            training_rows=len(job["training"]),
            validation_rows=len(job["validation"]),
            training_requests=len({s.request_hash for s in job["training"]}),
            validation_requests=len({s.request_hash for s in job["validation"]}),
            training_signature=signature(job["training"]),
            validation_signature=signature(job["validation"]),
            precision_epochs=sorted(
                {s.precision_epoch for s in (*job["training"], *job["validation"])}
            ),
            baseline_nmse=before,
            candidate_nmse=after,
            limits=asdict(self.limits),
            working_charge_bytes=job["charge"],
            gpu_steps=job["gpu_steps"],
            completed_at=completed_at,
            oldest_sample_at=min(
                s.captured_at for s in (*job["training"], *job["validation"])
            ),
            elapsed_seconds=completed_at - job["started"],
            runtime_fingerprint=dict(
                torch=torch.__version__,
                hip=torch.version.hip,
                gpu=torch.cuda.get_device_name(self.pool.device),
                native_library_sha256=hashlib.sha256(
                    Path(self.pool.ops.library._name).read_bytes()
                ).hexdigest(),
                linear_kernel=self.pool.ops.linear_kernel,
                grouped_decode=getattr(self.pool.ops, "grouped_decode_identity", None),
                selected_kv=getattr(self.pool.ops, "selected_kv_identity", None),
                chunk_control=getattr(self.pool.ops, "chunk_control_identity", None),
                routed_execution=getattr(
                    self.pool.ops, "routed_execution_identity", None
                ),
                compressor_projection=getattr(
                    self.pool.ops, "compressor_projection_identity", None
                ),
                attention_score_reuse=getattr(
                    self.pool.ops, "attention_score_reuse_identity", None
                ),
                router_projection=getattr(
                    self.pool.ops, "router_projection_identity", None
                ),
                batched_chunk_index=getattr(
                    self.pool.ops, "batched_chunk_index_identity", None
                ),
                hc_projection=dict(
                    getattr(
                        self.pool.ops, "hc_projection_identity", dict(mode="source")
                    )
                ),
                integer_library_sha256=(
                    hashlib.sha256(
                        Path(self.pool.ops.integer_fp4_library._name).read_bytes()
                    ).hexdigest()
                    if self.pool.ops.linear_kernel
                    in (
                        "fp4_integer",
                        "fp4_integer_fp8_tiled",
                        "fp4_integer_fp8_vector",
                    )
                    else None
                ),
                fp8_vector_library_sha256=(
                    getattr(self.pool.ops, "fp8_vector_identity", None)
                    if self.pool.ops.linear_kernel == "fp4_integer_fp8_vector"
                    else None
                ),
            ),
            publication_authorized=False,
            scope="Local complete-expert held-out error screen; global model quality/performance validation is still required",
        )
        self.job = None
        return self.last_report

    def cancel(self):
        if self.job is not None and self.job["ticket"] is not None:
            self.job["ticket"].cancel()
        self.job = None
