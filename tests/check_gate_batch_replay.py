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
layer = data["layer"] if "captures" in data else int(data["prefix"].split(".")[1])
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
    x = (
        (data["captures"][0]["x"] if "captures" in data else data["first_x"])
        .reshape(-1, args.dim)
        .cuda()
    )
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
        if "captures" in data:
            result["captured_input_exact"] = torch.equal(
                data["captures"][0]["x"], data["captures"][2]["x"]
            )
            result["captured_projection_exact"] = torch.equal(
                data["projections"][0], data["projections"][2]
            )
            result["captured_weights_exact"] = torch.equal(
                data["captures"][0]["weights"], data["captures"][2]["weights"]
            )
            result["projection_capture_matches_replay"] = torch.equal(
                scores.cpu(), data["projections"][0]
            )
            result["weight_capture_matches_replay"] = torch.equal(
                weights.cpu(), data["captures"][0]["weights"]
            )
            result["weight_replay_exact"] = all(
                torch.equal(gate(x)[0], weights) for _ in range(8)
            )
        if "captures" in data:
            stages = {}
            for iteration in range(8):
                current = {}
                current["divide"] = scores / base.gate_temp
                current["softplus"] = torch.nn.functional.softplus(current["divide"])
                current["sqrt"] = current["softplus"].sqrt()
                current["biased"] = current["sqrt"] + base.bias
                current["topk"] = current["biased"].topk(base.topk, dim=-1)[1]
                current["gather"] = current["sqrt"].gather(1, current["topk"])
                if iteration == 0:
                    stage_first = {k: v.clone() for k, v in current.items()}
                for k, v in current.items():
                    stages[k] = stages.get(k, True) and torch.equal(v, stage_first[k])
            result["postprocess_stage_replay"] = stages
        print(json.dumps(result, indent=2), flush=True)
        assert (
            result["projection_exact"]
            and result["indices_exact"]
            and result["weights_exact"]
            and result.get("weight_replay_exact", True)
        )
finally:
    checkpoint.close()
