"""Real expert and synthetic disjoint vectors: complete calibration pipeline."""

import argparse
import ctypes
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import torch
from types import SimpleNamespace
from ds41_calibration import ExpertCalibration
from ds41_calibration_policy import CalibrationLimits
from ds41_checkpoint import NativeCheckpoint
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_idle import IdleCalibration
from ds41_gpu_experts import GpuExpertPool
from ds41_quantization_service import QuantizationService
from ds41_samples import SampleBank
from ds41_initial_tiers import LocalInitialTiers
from ds41_transitions import VersionTransitions

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--idle", action="store_true")
p.add_argument("--focused", action="store_true")
p.add_argument("--expire-samples", action="store_true")
p.add_argument("--initial-tiers", action="store_true")
a = p.parse_args()
if a.focused and not a.idle:
    p.error("focused capture qualification requires idle evaluation")
if a.expire_samples and a.idle:
    p.error("sample-expiry qualification uses the direct calibration path")
if a.initial_tiers and not a.idle:
    p.error("initial tier qualification requires idle evaluation")
checkpoint = NativeCheckpoint(a.catalog)
service = pool = policy_transitions = None
torch.manual_seed(7021)
try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        service = QuantizationService(checkpoint, root)
        key = ("main", 0, 0)
        base = service.request(key).result(30)
        baseline = ExpertVersion(key, base.key, base.record_id)
        pool = GpuExpertPool(
            checkpoint, gpu_budget=3 * 18800640, sidecars=service.store
        )
        bank = SampleBank(sample_every=1, calibration_focus=a.focused)
        calibration = ExpertCalibration(pool, service, bank)
        assert not calibration.begin(baseline)
        assert calibration.last_report["reason"] == "insufficient_rows"
        for split in ("training", "validation"):
            requests = [
                str(i) for i in range(1000) if bank.request_identity(str(i))[1] == split
            ][:2]
            scale = torch.ones(5120)
            scale[::4] = 4
            x = (torch.randn(8, 5120) * scale).to(torch.bfloat16)
            for index, row in enumerate(x):
                values = ctypes.string_at(row.data_ptr(), 10240)
                assert bank.offer(
                    key,
                    requests[index % 2],
                    index,
                    0,
                    5120,
                    lambda v=values, i=index: (v, 0.2 + i * 0.15),
                    phase="prefill",
                )
        # Native feature extraction retains the same complete-FFN arithmetic.
        x = torch.randn((2, 5120), device="cuda", dtype=torch.bfloat16)
        routing = torch.ones((2, 1), device="cuda", dtype=torch.float32)
        with pool.acquire_version(ExpertVersion(key)) as lease:
            hidden = lease.calibration_hidden(x, routing)
            explicit = lease._version.module.w2(hidden).cpu()
            reference = lease.execute(x, routing).cpu()
            assert torch.equal(explicit, reference)
        idle = None
        manifest = PrecisionManifest()
        if a.initial_tiers:
            policy_transitions = VersionTransitions(pool, manifest)
        initial_policy = (
            LocalInitialTiers(
                manifest,
                policy_transitions,
                source_identity=checkpoint.metadata["source_identity"],
                limits=calibration.limits,
                retention=SimpleNamespace(preferred=lambda count: []),
                size_estimator=lambda target: (
                    pool._bytes(key),
                    pool._compact_bytes(target)[0],
                ),
                capacity_estimator=lambda: 1,
                min_residence_seconds=0,
            )
            if a.initial_tiers
            else None
        )
        if a.idle:
            idle = IdleCalibration(
                calibration,
                manifest,
                grace_seconds=0,
                report_path=(
                    Path(root) / "idle-latest-evaluation.json" if a.focused else None
                ),
                on_evaluation=(
                    initial_policy.consider if initial_policy is not None else None
                ),
            )
        else:
            assert calibration.begin(baseline)
            if a.expire_samples:
                expired_at = time.monotonic() - calibration.limits.max_age_seconds - 1
                for split in ("training", "validation"):
                    calibration.job[split] = tuple(
                        replace(row, captured_at=expired_at)
                        for row in calibration.job[split]
                    )
        deadline = time.monotonic() + 600
        while (
            calibration.last_report is None
            or calibration.last_report.get("status") != "evaluated"
        ):
            assert time.monotonic() < deadline
            progress = (
                idle.tick(idle=True, allow_background=True)
                if idle is not None
                else calibration.step()
            )
            if progress.get("phase") in ("quantizing", "initial_quantization"):
                time.sleep(0.005)
            assert progress.get("status") != "error", progress
        result = calibration.last_report
        assert result["status"] == "evaluated" and not result["publication_authorized"]
        if a.expire_samples:
            assert result["decision"] == "reject_invalid_or_stale_samples", result
        else:
            assert result["coverage_reason"] is None, result
        assert result["training_signature"] != result["validation_signature"]
        assert result["candidate"]["artifact"]["calibration_sha256"] != "none"
        if initial_policy is not None:
            assert result["initial_choice"] is None, result
            assert initial_policy.stats()["staged"] == 0
            assert initial_policy.stats()["skipped"] == {"no_eligible_initial_tier": 1}
        if idle is not None:
            assert idle.estimated_error(baseline) == max(
                result["baseline_nmse"].values()
            )
            result["version_matched_upgrade_hint_verified"] = True
        if a.focused:
            assert bank.stats()["retained"] == 0
            assert bank.stats()["focus_targets"] == []
            assert not bank.capture_allowed(key)
            assert (Path(root) / "idle-evaluations/main-0-0.json").is_file()
            assert bank.offer(
                ("main", 0, 1),
                requests[0],
                0,
                0,
                5120,
                lambda: (values, 1.0),
                phase="prefill",
            )
            result["focused_cohort_released_and_advanced"] = True
        assert result["gpu_steps"] == 8, result["gpu_steps"]
        # Cancellation before work must release the retained job snapshot.
        if not a.focused:
            assert calibration.begin(baseline)
            calibration.cancel()
        assert calibration.job is None
        assert manifest.snapshot().epoch == 0
        if idle is not None:
            idle.close()
        print(
            json.dumps(
                dict(
                    status="PASS",
                    report=result,
                    idle_coordinator=None if idle is None else idle.stats(),
                    native_feature_path_exact=True,
                    insufficient_coverage_skipped=True,
                    cancel_released_job=not a.focused,
                    expired_snapshot_rejected=a.expire_samples,
                    initial_policy=(
                        None if initial_policy is None else initial_policy.stats()
                    ),
                    scope="Real main/0/0 and synthetic disjoint request-grouped inputs; validates bounded calibration mechanics, not actual-workload/global quality or TPS",
                ),
                indent=2,
            )
        )
finally:
    if policy_transitions is not None:
        policy_transitions.close()
    if pool is not None:
        pool.close()
    if service is not None:
        service.close()
    checkpoint.close()
