"""Released model with one genuinely routed compact expert and frozen replay."""

import argparse
import json
from pathlib import Path
import tempfile
import time
import torch
from ds41_artifacts import SidecarStore
from ds41_expert_versions import ExpertVersion
from ds41_model import TargetRuntime
from ds41_retention import RequestRetention
from ds41_routes import RouteJournal
from ds41_quantization_service import QuantizationService
from ds41_quality import distribution_metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--auto-promote", action="store_true")
p.add_argument("--quality-ranked", action="store_true")
p.add_argument(
    "--native-linear-kernel",
    choices=("reference", "fp4_integer_fp8_tiled", "fp4_integer_fp8_vector"),
    default="reference",
)
a = p.parse_args()
if a.quality_ranked and not a.auto_promote:
    p.error("quality ranking requires automatic native promotion")
runtime = service = None
try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        runtime = TargetRuntime(
            a.catalog,
            max_context=64,
            expert_budget=32 << 30,
            sidecars=SidecarStore(root),
            route_journal=RouteJournal(max_pending=2560) if a.auto_promote else None,
            retention_policy=RequestRetention() if a.auto_promote else None,
            native_promotions=a.auto_promote and not a.quality_ranked,
            stable_routing=a.quality_ranked,
            native_linear_kernel=a.native_linear_kernel,
        )
        estimated = []
        if a.quality_ranked:

            def estimate(version):
                estimated.append(version)
                return 0.25  # Explicit synthetic hint for lifecycle qualification.

            runtime.enable_native_promotions(quality_estimator=estimate)
        ids = torch.tensor(
            [
                runtime.tokenizer.encode(
                    "The capital of France is", add_special_tokens=True
                )
            ],
            device="cuda",
        )
        deadline = time.monotonic() + 600
        native_snapshot = runtime.precision_manifest.snapshot()
        token, score, _ = runtime.forward(ids, precision_snapshot=native_snapshot)
        reference = score.cpu()
        selected = min(
            key for key in runtime.pool._versions if key[0] == "main" and key[1] == 0
        )
        service = QuantizationService(runtime.checkpoint, root)
        result = service.request(selected).result(30)
        compact = ExpertVersion(selected, result.key, result.record_id)
        native = ExpertVersion(selected)
        native_hint_checks = []
        job = runtime.precision_transitions.stage(compact)
        while not job.future.done():
            assert time.monotonic() < deadline
            time.sleep(0.002)
        observed = []
        original = runtime.pool.acquire_version

        def track(reference, **kwargs):
            observed.append(reference)
            return original(reference, **kwargs)

        runtime.pool.acquire_version = track
        runtime.reset()
        mixed_token, mixed_score, _ = runtime.forward(ids)
        assert compact in observed, "compact expert was not used in real routing"
        assert runtime.last_precision_epoch == 1
        if a.auto_promote:
            if a.quality_ranked:
                assert compact in estimated, "active compact version was not scored"
                assert runtime.native_promotions.quality_errors == 0
            assert runtime.native_promotions.staged == 1
            assert selected in runtime.precision_transitions.pending
            assert runtime.precision_manifest.snapshot().version(selected) == compact
            job = runtime.precision_transitions.pending[selected]
            while not job.future.done():
                assert time.monotonic() < deadline
                time.sleep(0.002)
            # Keep this request's accepted usage alive. A reset intentionally
            # removes its retention hints and cannot test stale-version remapping.
            handle = runtime.begin_transaction()
            assert runtime.precision_manifest.snapshot().version(selected) == native
            assert selected in runtime.pool._preferred_versions
            assert compact not in runtime.pool._preferred_versions
            assert (
                runtime._contexts._valid_saved(handle).precision.version(selected)
                == native
            )
            native_hint_checks.append(True)
            runtime.commit_transaction(handle)
        # Replaying the old transaction view must not inherit the published tier.
        observed.clear()
        runtime.reset()
        replay, replayed, _ = runtime.forward(ids, precision_snapshot=native_snapshot)
        assert compact not in observed
        assert torch.equal(reference, replayed.cpu())
        assert int(token.item()) == int(replay.item())
        native = ExpertVersion(selected)
        if not a.auto_promote:
            job = runtime.precision_transitions.stage(native)
            while not job.future.done():
                assert time.monotonic() < deadline
                time.sleep(0.002)
        runtime.reset()
        promoted, promoted_score, _ = runtime.forward(ids)
        assert runtime.last_precision_epoch == 2
        assert torch.equal(reference, promoted_score.cpu())
        if a.auto_promote:
            assert native_hint_checks, "pre-use promotion hint was not observed"
        error = mixed_score.cpu() - reference
        print(
            json.dumps(
                dict(
                    status="PASS",
                    automatic_native_promotion=a.auto_promote,
                    quality_ranked=a.quality_ranked,
                    quality_hint_is_synthetic_fixture=a.quality_ranked,
                    native_linear_kernel=a.native_linear_kernel,
                    native_retention_remapped_before_next_transaction=bool(
                        native_hint_checks
                    ),
                    changed_expert=selected,
                    compact_expert_actually_executed=True,
                    native_first_token=int(token.item()),
                    mixed_first_token=int(mixed_token.item()),
                    mixed_logit_nmse=float(
                        error.square().sum() / reference.square().sum().clamp_min(1e-30)
                    ),
                    output_distribution=distribution_metrics(
                        reference, mixed_score.cpu()
                    ),
                    frozen_native_replay_logits_exact=True,
                    promoted_native_logits_exact=True,
                    final_precision_epoch=runtime.last_precision_epoch,
                    scope="Released full target explicit one-expert mixed tier and snapshot replay; not automatic policy, acceptable model quality, MTP or TPS acceptance",
                ),
                indent=2,
            )
        )
finally:
    if service is not None:
        service.close()
    if runtime is not None:
        runtime.close()
