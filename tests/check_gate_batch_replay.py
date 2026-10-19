"""Actual routed-input case: native gate batch versus individual rows."""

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
p.add_argument("--input-case", type=Path, required=True)
a = p.parse_args()
data = torch.load(a.input_case, map_location="cpu", weights_only=True)
layer = int(data["prefix"].split(".")[1])
checkpoint = NativeCheckpoint(a.catalog)
try:
    assert checkpoint.metadata["source_identity"] == data["source_identity"]
    root = Path(checkpoint.metadata["source_root"])
    sys.path.insert(0, str(root / "inference"))
    sys.modules["kernel"] = ds41_official_kernels
    spec = importlib.util.spec_from_file_location(
        "ds41_gate_batch_reference", root / "inference/model.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    config = json.loads((root / "inference/config.json").read_text())
    config["vision_n_layers"] = 0
    args = m.ModelArgs(**config)
    with torch.device("meta"), m.set_dtype(torch.bfloat16):
        base = m.Gate(layer, args)
    for name, limit in [("weight", 4 << 20), ("bias", 4096)]:
        setattr(
            base,
            name,
            torch.nn.Parameter(
                checkpoint.tensor(f"layers.{layer}.ffn.gate.{name}", max_bytes=limit),
                requires_grad=False,
            ),
        )
    gate = NativeGate(base)
    x = data["first_x"].reshape(-1, args.dim).cuda()
    with torch.inference_mode(), vendor_math():
        weights, indices = gate(x)
        separate = [gate(row.unsqueeze(0)) for row in x]
        ref_weights = torch.cat([v[0] for v in separate])
        ref_indices = torch.cat([v[1] for v in separate])
        scores = gate.projection(x.float())
        ref_scores = torch.cat([gate.projection(row.unsqueeze(0).float()) for row in x])
        result = dict(
            layer=layer,
            rows=x.shape[0],
            projection_exact=torch.equal(scores, ref_scores),
            indices_exact=torch.equal(indices, ref_indices),
            weights_exact=torch.equal(weights, ref_weights),
            max_abs_weight_error=float((weights - ref_weights).abs().max()),
            weight_nmse=float(
                (weights - ref_weights).square().sum() / ref_weights.square().sum()
            ),
            scope="Isolated actual-input batch invariance; not whole-model quality",
        )
        print(json.dumps(result, indent=2), flush=True)
        assert (
            result["projection_exact"]
            and result["indices_exact"]
            and result["weights_exact"]
        )
finally:
    checkpoint.close()
