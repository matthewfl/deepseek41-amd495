"""Tiny held-out-row screen of runtime importance quantization on real experts.

One saved request: neither independent-request quality nor publication approval.
"""

import argparse
import json
from pathlib import Path
import time
import hashlib
from types import SimpleNamespace
from ds41_calibration import ExpertCalibration
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_quantize import ExpertQuantizer, Fp2ExpertModule
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
report = dict(status="setup", scope=__doc__, candidate_approved=False, experts=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    data = torch.load(
        "cache/gate36-replay-case.pt", map_location="cpu", weights_only=True
    )
    assert data["source_identity"] == checkpoint.metadata["source_identity"]
    ops = NativeOps()
    codec = ExpertQuantizer()
    calibration = ExpertCalibration.__new__(ExpertCalibration)
    calibration.pool = SimpleNamespace(ops=ops)
    report["source_identity"] = data["source_identity"]
    report["capture_sha256"] = hashlib.sha256(
        Path("cache/gate36-replay-case.pt").read_bytes()
    ).hexdigest()
    report["importance_method"] = (
        "runtime native-QAT activation values; router-weighted gate/up"
    )
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    with torch.inference_mode():
        for expert in (76, 181):
            capture = data["captures"][0]
            row, slot = torch.where(capture["indices"] == expert)
            x = capture["x"][row].cuda()
            routing = capture["weights"][row, slot, None].cuda()
            assert len(x) >= 9
            train = x[:4]
            train_routing = routing[:4]
            valid = x[4:]
            valid_routing = routing[4:]
            assert (
                not (train[:, None, :] == valid[None, :, :]).all(-1).any()
            ), "overlapping input rows"
            native = {}
            for name in ("w1", "w3", "w2"):
                v = checkpoint.linear(
                    f"layers.36.ffn.experts.{expert}.{name}", max_bytes=64 << 20
                )
                native[name] = (v.weight, v.scale)
            source = NativeExpertModule(
                native, ops, data["source_identity"], limit=config["swiglu_limit"]
            )
            hidden = source.calibration_hidden(train, train_routing)
            expected = source(valid, valid_routing)
            modes = {}
            for weighted in (False, True):
                start = time.monotonic()
                packed = {}
                for name, (w, s) in native.items():
                    activation = hidden if name == "w2" else train
                    importance = (
                        (
                            calibration._activation_values(activation).square()
                            * (1.0 if name == "w2" else train_routing.square())
                        )
                        .mean(0)
                        .cpu()
                        .contiguous()
                        if weighted
                        else None
                    )
                    packed[name] = codec.quantize(
                        w.cpu(), s.cpu(), importance=importance, workers=32
                    ).cuda()
                torch.cuda.synchronize()
                prepare = time.monotonic() - start
                model = Fp2ExpertModule(
                    packed, ops, data["source_identity"], limit=config["swiglu_limit"]
                )
                actual = model(valid, valid_routing)
                assert torch.isfinite(actual).all()
                nmse = float(
                    (actual.float() - expected.float()).square().sum()
                    / expected.float().square().sum()
                )
                modes["importance" if weighted else "uniform"] = dict(
                    validation_ffn_nmse=nmse,
                    prepare_seconds=prepare,
                    payload_bytes=sum(v.numel() for v in packed.values()),
                )
            record = dict(
                layer=36,
                expert=expert,
                training_rows=len(train),
                validation_rows=len(valid),
                modes=modes,
            )
            report["experts"].append(record)
            save()
            print(json.dumps(record), flush=True)
    report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    checkpoint.close()
    save()
