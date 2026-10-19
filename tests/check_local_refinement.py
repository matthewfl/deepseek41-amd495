"""Tiny synthetic FP4 expert: idle calibration through live GPU refinement.

Source weights are exactly FP2-representable and the initial compact fixture is
deliberately zeroed. This exercises a genuinely accepted local calibration, not
the quality of a released DeepSeek expert or model throughput.
"""

import ctypes
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import torch
from catalog_fixture import make_checkpoint, write_header
from ds41_checkpoint import NativeCheckpoint
from ds41_quantization_service import QuantizationService
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_gpu_experts import GpuExpertPool
from ds41_samples import SampleBank
from ds41_calibration import ExpertCalibration
from ds41_idle import IdleCalibration
from ds41_refinement import LocalRefinements
from ds41_initial_tiers import LocalInitialTiers
from ds41_transitions import VersionTransitions
from ds41_artifacts import ArtifactKey
from ds41_quality import tensor_metrics

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--initial-tier", action="store_true")
args = parser.parse_args()
spec = importlib.util.spec_from_file_location(
    "fixture_catalog", root / "tools/build_catalog.py"
)
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)
torch.manual_seed(495)
checkpoint = service = pool = transitions = idle = None
proceed = threading.Event()
try:
    with tempfile.TemporaryDirectory(dir=root / "cache") as directory:
        directory = Path(directory)
        source = directory / "source"
        header, payload, _ = make_checkpoint(source)
        for name, tensor in header.items():
            if ".ffn.experts." not in name:
                continue
            lo, hi = tensor["data_offsets"]
            if name.endswith("scale"):
                payload[lo:hi] = bytes([123]) * (hi - lo)
            else:
                # Native E2M1 {-1,0,1,2} at a power-of-two scale, with diverse
                # rows. The existing FP2 quantizer can represent these exactly.
                codes = torch.tensor([10, 0, 2, 4], dtype=torch.uint8)
                values = codes[torch.randint(4, (2 * (hi - lo),))]
                # Keep max_abs/2 at the exact scale in every half-block. The
                # reused fitter searches only five scales around that center;
                # an absent endpoint can otherwise exclude an exact fit.
                values.reshape(-1, 16)[:, :4] = codes
                packed = values[::2] | (values[1::2] << 4)
                payload[lo:hi] = bytes(packed.tolist())
        write_header(source, header, payload)
        path = directory / "fixture.sqlite"
        catalog.build_catalog(source, path, "0" * 40)
        checkpoint = NativeCheckpoint(path)
        service = QuantizationService(checkpoint, directory / "sidecars")
        key = ("main", 0, 0)
        initial = service.request(key).result(30)
        encoded = service.store.get(initial.key)
        bad_payloads = {}
        for name, value in encoded.payloads.items():
            data = bytearray(value)
            for begin in range(0, len(data), 10):
                data[begin : begin + 8] = bytes([85]) * 8  # Every FP2 code is zero.
            bad_payloads[name] = bytes(data)
        bad_record = (
            service.store.put(initial.key, encoded.shapes, bad_payloads)
            if not args.initial_tier
            else None
        )
        baseline = (
            ExpertVersion(key)
            if args.initial_tier
            else ExpertVersion(key, initial.key, bad_record)
        )
        low_bytes = sum(map(len, bad_payloads.values()))
        pool = GpuExpertPool(checkpoint, gpu_budget=1 << 20, sidecars=service.store)
        manifest = PrecisionManifest()
        if not args.initial_tier:
            assert manifest.publish(baseline, expected=ExpertVersion(key))
        frozen = manifest.snapshot()
        transitions = VersionTransitions(pool, manifest)
        samples = SampleBank(sample_every=1)
        for split in ("training", "validation"):
            requests = [
                str(i)
                for i in range(1000)
                if samples.request_identity(str(i))[1] == split
            ][:2]
            for i, row in enumerate(torch.randn(8, 64).to(torch.bfloat16)):
                raw = ctypes.string_at(row.data_ptr(), row.numel() * 2)
                assert samples.offer(
                    key,
                    requests[i % 2],
                    i,
                    1,
                    64,
                    lambda raw=raw: (raw, 0.75),
                    phase="decode",
                )
        calibration = ExpertCalibration(pool, service, samples)
        policy_options = (
            dict(
                retention=SimpleNamespace(preferred=lambda count: []),
                size_estimator=lambda target: (
                    pool._bytes(key),
                    pool._compact_bytes(target)[0],
                ),
                capacity_estimator=lambda: 1,
                min_residence_seconds=0,
            )
            if args.initial_tier
            else {}
        )
        policy = (LocalInitialTiers if args.initial_tier else LocalRefinements)(
            manifest,
            transitions,
            source_identity=checkpoint.metadata["source_identity"],
            limits=calibration.limits,
            **policy_options,
        )
        old_bytes = pool._bytes(key) if args.initial_tier else low_bytes
        entered = threading.Event()
        read_record = service.store.read_record
        controls = {}

        def evaluate(report):
            if args.initial_tier:
                assert report["initial_choice"] == "baseline", report
                assert report["decision"] == "reject_no_improvement", report
            else:
                assert report["decision"] == "local_candidate", report
            raw = report[report["initial_choice"] if args.initial_tier else "candidate"]
            target = ExpertVersion(
                tuple(raw["key"]), ArtifactKey(**raw["artifact"]), raw["record_id"]
            )
            with pool.acquire_version(target) as candidate:
                controls["output"] = candidate.execute(x, route).cpu()
            controls["native_comparison"] = tensor_metrics(
                reference, controls["output"]
            )
            record = read_record(target.artifact, target.record_id)
            controls["weight_errors"] = {}
            with pool.acquire_version(ExpertVersion(key)) as native:
                for name, data in record.payloads.items():
                    n, k = record.shapes[name]
                    packed = torch.frombuffer(
                        bytearray(data), dtype=torch.uint8
                    ).reshape(n, k // 32, 10)
                    decoded = service.quantizer.decode(packed)
                    linear = getattr(native._version.module, name)
                    source_weight = (
                        pool.ops.expand_fp4_bf16(
                            linear.weight, linear.scale, max_bytes=1 << 20
                        )
                        .float()
                        .cpu()
                    )
                    controls["weight_errors"][name] = tensor_metrics(
                        source_weight, decoded
                    )
            # Retain the active old lease, remove the evaluated candidate, then
            # force a fresh, gated sidecar load through the real staging worker.
            pool.set_budget(old_bytes, reclaim=True)
            assert pool.stats()["resident_payload_bytes"] == old_bytes
            pool.set_budget(old_bytes + low_bytes)
            target_id = raw["record_id"]

            def gated(artifact, record_id):
                if record_id == target_id:
                    entered.set()
                    assert proceed.wait(10), "refinement load gate timeout"
                return read_record(artifact, record_id)

            service.store.read_record = gated
            assert policy.consider(report)["status"] == "staged"

        idle = IdleCalibration(
            calibration,
            manifest,
            grace_seconds=0,
            report_path=directory / "evaluation.json",
            on_evaluation=evaluate,
        )
        x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
        route = torch.full((2, 1), 0.75, device="cuda", dtype=torch.float32)
        with pool.acquire_version(ExpertVersion(key)) as lease:
            reference = lease.execute(x, route).cpu()
        with pool.acquire_version(baseline) as old:
            original = old.execute(x, route).cpu()
            assert reference.any()
            if args.initial_tier:
                assert torch.equal(original, reference)
            else:
                assert not original.any()
            deadline = time.monotonic() + 60
            while (
                calibration.last_report is None
                or calibration.last_report.get("status") != "evaluated"
            ):
                assert time.monotonic() < deadline, "idle calibration timeout"
                result = idle.tick(idle=True, allow_background=True)
                assert result.get("status") != "error", result
                time.sleep(0.002)
            assert entered.wait(5), "refinement did not load its immutable sidecar"
            assert manifest.snapshot().version(key) == baseline
            assert not transitions.pending[key].future.done()
            for _ in range(3):
                assert torch.equal(old.execute(x, route).cpu(), original)
            proceed.set()
            while not transitions.pending[key].future.done():
                assert time.monotonic() < deadline
                time.sleep(0.002)
            assert manifest.snapshot().version(key) == baseline
            publication = transitions.poll()
            assert publication[0]["status"] == "published", publication
            selected = manifest.snapshot().version(key)
            with pool.acquire_version(selected) as current:
                actual = current.execute(x, route).cpu()
                assert torch.equal(actual, controls["output"])
                assert (
                    controls["native_comparison"]["nmse"] < calibration.limits.max_nmse
                )
                assert torch.equal(actual, reference)
                assert all(v["nmse"] == 0 for v in controls["weight_errors"].values())
            assert frozen.version(key) == baseline
            assert torch.equal(old.execute(x, route).cpu(), original)
        service.store.read_record = read_record
        if args.initial_tier:
            policy.tick()
            assert policy.stats()["pending_nominations"] == 0
        print(
            json.dumps(
                dict(
                    status="PASS",
                    initial_tier=args.initial_tier,
                    report=calibration.last_report,
                    policy=policy.stats(),
                    publication=publication,
                    transitions=transitions.stats(),
                    baseline_executes_during_gated_load=True,
                    candidate_replay_after_owner_publication_exact=True,
                    candidate_native_comparison=controls["native_comparison"],
                    candidate_weight_errors=controls["weight_errors"],
                    frozen_baseline_remains_usable=True,
                    scope="Synthetic 64x32 expert with exact FP2 source; initial mode starts native, refinement mode starts with a deliberately zeroed compact sidecar. Actual quantizer, held-out GPU calibration, idle callback and async GPU publication. Not released-model quality or TPS evidence.",
                ),
                indent=2,
            )
        )
finally:
    proceed.set()
    if idle is not None:
        idle.close()
    if transitions is not None:
        transitions.close()
    if pool is not None:
        pool.close()
    if service is not None:
        service.close()
    if checkpoint is not None:
        checkpoint.close()
