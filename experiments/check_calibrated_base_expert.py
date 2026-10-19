"""Compare existing calibrated FP2S expert bytes with our quantizer and native."""

import json
from pathlib import Path
import torch
from inspect_resident_base import CompactHeader
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_quantize import ExpertQuantizer, Fp2ExpertModule
from ds41_native import NativeOps

checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
header = CompactHeader()
records = []
try:
    data = torch.load(
        "cache/gate36-replay-case.pt", map_location="cpu", weights_only=True
    )
    assert data["source_identity"] == checkpoint.metadata["source_identity"]
    capture = data["captures"][0]
    ops = NativeOps()
    quantizer = ExpertQuantizer()
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    with torch.inference_mode():
        for expert in (76, 181):
            row, slot = torch.where(capture["indices"] == expert)
            x = capture["x"][row].cuda()
            routing = capture["weights"][row, slot, None].cuda()
            assert len(x) >= 8
            payload = header.expert(36, expert)
            native = {}
            calibrated = {}
            local = {}
            errors = {}
            for name in ("w1", "w3", "w2"):
                dense = checkpoint.linear(
                    f"layers.36.ffn.experts.{expert}.{name}", max_bytes=64 << 20
                )
                native[name] = (dense.weight, dense.scale)
                item = payload[name]
                compact = torch.frombuffer(
                    bytearray(item["data"]), dtype=torch.uint8
                ).reshape(item["shape"])
                # Both paths use the exact same uniform signed type107 codec.
                original = (
                    ops.expand_fp4_bf16(dense.weight, dense.scale, max_bytes=64 << 20)
                    .float()
                    .cpu()
                )
                decoded = quantizer.decode(compact)
                errors[name] = float(
                    (decoded - original).square().sum() / original.square().sum()
                )
                calibrated[name] = compact.cuda()
                local[name] = quantizer.quantize(
                    dense.weight.cpu(), dense.scale.cpu(), workers=32
                ).cuda()
            source = NativeExpertModule(
                native, ops, data["source_identity"], limit=config["swiglu_limit"]
            )
            expected = source(x, routing)
            modes = {}
            for label, matrices in (
                ("calibrated_release", calibrated),
                ("local_uniform", local),
            ):
                module = Fp2ExpertModule(
                    matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
                )
                actual = module(x, routing)
                assert torch.isfinite(actual).all()
                modes[label] = dict(
                    nmse=float(
                        (actual.float() - expected.float()).square().sum()
                        / expected.float().square().sum()
                    ),
                    bytes=sum(v.numel() for v in matrices.values()),
                )
            record = dict(
                layer=36,
                expert=expert,
                saved_routed_rows=len(x),
                projection_weight_nmse=errors,
                full_ffn=modes,
                source_identity=data["source_identity"],
                quantized_file=str(header.path),
                payload_sha256={k: v["sha256"] for k, v in payload.items()},
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            Path("records/calibrated-base-expert.json").write_text(
                json.dumps(
                    dict(
                        scope="two actual experts, one saved request; not independent held-out calibration or model quality",
                        records=records,
                    ),
                    indent=2,
                )
                + "\n"
            )
finally:
    header.close()
    checkpoint.close()
