"""Released layer-36 gate using existing native BF16/F32 projection."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import NativeGate
from ds41_vendor import vendor_math
import ds41_official_kernels

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
checkpoint = NativeCheckpoint(a.catalog)
try:
    root = Path(checkpoint.metadata["source_root"])
    sys.path.insert(0, str(root / "inference"))
    sys.modules["kernel"] = ds41_official_kernels
    spec = importlib.util.spec_from_file_location(
        "ds41_gate_reference", root / "inference/model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    config = json.loads((root / "inference/config.json").read_text())
    config["vision_n_layers"] = 0
    args = m.ModelArgs(**config)
    with torch.device("meta"), m.set_dtype(torch.bfloat16):
        base = m.Gate(36, args)
    base.weight = torch.nn.Parameter(
        checkpoint.tensor("layers.36.ffn.gate.weight", max_bytes=4 << 20),
        requires_grad=False,
    )
    base.bias = torch.nn.Parameter(
        checkpoint.tensor("layers.36.ffn.gate.bias", max_bytes=4096),
        requires_grad=False,
    )
    candidate = NativeGate(base)
    rows = []
    torch.manual_seed(49536)
    with torch.inference_mode(), vendor_math():
        for batch in (1, 24):
            x = torch.randn(batch, args.dim, device="cuda", dtype=torch.bfloat16)
            reference, ids = base(x)
            actual, native_ids = candidate(x)
            assert torch.equal(ids, native_ids)
            nmse = float((actual - reference).square().sum() / reference.square().sum())
            assert nmse < 1e-10
            for _ in range(3):
                scratch = torch.empty(16 << 20, device="cuda", dtype=torch.uint8)
                scratch.fill_(17)
                del scratch
                repeated, repeated_ids = candidate(x)
                assert torch.equal(actual, repeated) and torch.equal(
                    native_ids, repeated_ids
                )

            def measure(call):
                for _ in range(3):
                    call()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                for _ in range(15):
                    call()
                b.record()
                b.synchronize()
                return a.elapsed_time(b) / 15

            baseline = measure(lambda: base(x))
            proposed = measure(lambda: candidate(x))
            rows.append(
                dict(
                    batch=batch,
                    router_weight_dtype=str(base.weight.dtype),
                    score_dtype=str(actual.dtype),
                    indices_exact=True,
                    weight_nmse=nmse,
                    native_replay_exact=True,
                    reference_ms=baseline,
                    native_ms=proposed,
                    speedup=baseline / proposed,
                )
            )
    print(
        json.dumps(
            dict(
                status="PASS",
                source_identity=checkpoint.metadata["source_identity"],
                rows=rows,
                scope="Single released router, random BF16 inputs; no full-model accuracy claim",
            ),
            indent=2,
        )
    )
finally:
    checkpoint.close()
