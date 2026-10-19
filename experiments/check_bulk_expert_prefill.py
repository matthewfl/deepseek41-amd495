"""Bulk/resident GEMM feasibility on real expert inputs; not model TPS/quality."""

import argparse
import json
import statistics
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_vendor import TransientFp4Projection, vendor_linear

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rows", type=int, nargs="+", default=[128, 512])
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--output", type=Path, required=True)
a = parser.parse_args()
if any(r < 1 or r > 8192 for r in a.rows) or not 1 <= a.repeats <= 20:
    parser.error("rows must be 1..8192; repeats 1..20")
torch.set_num_threads(32)
torch.backends.cuda.matmul.allow_tf32 = False
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
records = []
try:
    data = torch.load(
        "cache/gate36-replay-case.pt", map_location="cpu", weights_only=True
    )
    assert data["source_identity"] == checkpoint.metadata["source_identity"]
    capture = data["captures"][0]
    ids, counts = capture["indices"].flatten().unique(return_counts=True)
    expert = int(ids[counts.argmax()])
    row, slot = torch.where(capture["indices"] == expert)
    saved_x = capture["x"][row].cuda()
    saved_route = capture["weights"][row, slot, None].cuda()
    matrices = {}
    for name in ("w1", "w3", "w2"):
        dense = checkpoint.linear(
            f'layers.{data["layer"]}.ffn.experts.{expert}.{name}', max_bytes=64 << 20
        )
        matrices[name] = (dense.weight, dense.scale)
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    ops = checkpoint._native_ops
    ops.set_linear_kernel("fp4_integer_fp8_vector")
    module = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )
    # Separate resident compute experiment: exact BF16 expansion, no requantization.
    expanded = [
        ops.expand_fp4_bf16(*matrices[n], max_bytes=64 << 20)
        for n in ("w1", "w3", "w2")
    ]
    assert all(w is not None for w in expanded)
    gate_up = torch.cat(expanded[:2], dim=0)
    down = expanded[2]
    del expanded
    resident_bytes = (gate_up.numel() + down.numel()) * 2
    grouped = TransientFp4Projection(512 << 20, grouped=True)
    bulk = TransientFp4Projection(512 << 20, grouped=False)

    def resident(x, routing):
        activation = bulk._activation(module.w1, x)
        assert activation is not None
        gate, up = vendor_linear(activation, gate_up).float().chunk(2, dim=-1)
        if module.limit > 0:
            gate = gate.clamp_max(module.limit)
            up = up.clamp(-module.limit, module.limit)
        hidden = (F.silu(gate) * up * routing).to(torch.bfloat16)
        activation = bulk._activation(module.w2, hidden)
        assert activation is not None
        return vendor_linear(activation, down)

    with torch.inference_mode():
        for rows in a.rows:
            ix = torch.arange(rows, device="cuda") % len(saved_x)
            x, route = saved_x[ix].contiguous(), saved_route[ix].contiguous()
            expected = None
            for mode in (
                "native",
                "grouped32",
                "bulk_transient",
                "bulk_resident_fused",
            ):
                executor = {"grouped32": grouped, "bulk_transient": bulk}.get(mode)
                for name in matrices:
                    getattr(module, name).transient_fp4 = executor
                call = (
                    (lambda: resident(x, route))
                    if mode == "bulk_resident_fused"
                    else (lambda: module(x, route))
                )
                actual = call()
                torch.cuda.synchronize()
                if expected is None:
                    expected = actual.clone()
                delta = actual.float() - expected.float()
                assert torch.isfinite(actual).all()
                samples = []
                for _ in range(a.repeats):
                    torch.cuda.synchronize()
                    begin, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    start = time.monotonic()
                    begin.record()
                    actual = call()
                    end.record()
                    end.synchronize()
                    samples.append(
                        dict(
                            wall_ms=(time.monotonic() - start) * 1000,
                            gpu_span_ms=begin.elapsed_time(end),
                        )
                    )
                record = dict(
                    mode=mode,
                    rows=rows,
                    layer=data["layer"],
                    expert=expert,
                    source_identity=data["source_identity"],
                    repeated_saved_rows=len(saved_x),
                    nmse=float(
                        delta.square().sum()
                        / expected.float().square().sum().clamp_min(1e-30)
                    ),
                    different=int((actual != expected).sum()),
                    wall_ms=statistics.median(s["wall_ms"] for s in samples),
                    gpu_span_ms=statistics.median(s["gpu_span_ms"] for s in samples),
                    expanded_resident_bytes=(
                        resident_bytes if mode == "bulk_resident_fused" else 0
                    ),
                    samples=samples,
                )
                records.append(record)
                a.output.write_text(
                    json.dumps(
                        dict(
                            scope="single expert; repeated real rows; no model TPS or global quality claim",
                            records=records,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                print(json.dumps(record), flush=True)
finally:
    checkpoint.close()
