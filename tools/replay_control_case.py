"""Replay captured HC operations without model loading or expert weights."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from ds41_official_kernels import hc_split_sinkhorn
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--case", type=Path, required=True)
p.add_argument("--config", type=Path, required=True)
a = p.parse_args()
data = torch.load(a.case, map_location="cpu", weights_only=True)
config = json.loads(a.config.read_text())
source = data["tensors"]
records = []


@torch.inference_mode()
def run(name, inputs):
    if name == "gate":
        x, weight, bias = inputs
        cfg = data["gate_config"]
        scores = F.linear(x.float(), weight.float()) / cfg["gate_temp"]
        if cfg["score_func"] == "softmax":
            scores = scores.softmax(-1)
        elif cfg["score_func"] == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + bias).topk(cfg["topk"], dim=-1)[1]
        weights = scores.gather(1, indices)
        if cfg["norm_topk_prob"] and cfg["topk"] > 1:
            weights /= weights.sum(-1, keepdim=True) + 1e-20
        weights *= cfg["route_scale"]
        return weights, indices
    if name == "hc_pre":
        x, pre = inputs
        return ((pre.unsqueeze(-1) * x.float()).sum(dim=2).to(x.dtype),)
    if name == "hc_post":
        x, residual, post, comb = inputs
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + (
            comb.unsqueeze(-1) * residual.unsqueeze(-2)
        ).sum(dim=2)
        return (y.type_as(x),)
    x, weight, scale, base = inputs
    x = x.flatten(2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + config["norm_eps"])
    mixes = F.linear(x, weight) * rsqrt
    return hc_split_sinkhorn(
        mixes,
        scale,
        base,
        config["hc_mult"],
        config["hc_sinkhorn_iters"],
        config["hc_eps"],
    )


for name in ("hc_mixes", "hc_pre", "hc_post") + (
    ("gate",) if "gate_config" in data else ()
):
    for call in range(1 if name == "gate" else 2):
        prefix = f"{name}:{call}"
        inputs = (
            [
                source[f"{prefix}:input:0"].cuda(),
                source["gate_weight"].cuda(),
                source["gate_bias"].cuda(),
            ]
            if name == "gate"
            else [
                source[f"{prefix}:input:{i}"].cuda()
                for i in range(2 if name == "hc_pre" else 4)
            ]
        )
        expected = [
            source[f"{prefix}:output:{i}"].cuda()
            for i in range(3 if name == "hc_mixes" else (2 if name == "gate" else 1))
        ]
        for stable in (False, True):
            first = None
            for repetition in range(5):
                with vendor_math() if stable else nullcontext():
                    outputs = run(name, inputs)
                torch.cuda.synchronize()
                if first is None:
                    first = [x.clone() for x in outputs]
                records.append(
                    dict(
                        node=prefix,
                        stable_blas=stable,
                        repetition=repetition,
                        captured_differences=[
                            int((x != y).sum()) for x, y in zip(outputs, expected)
                        ],
                        repeat_differences=[
                            int((x != y).sum()) for x, y in zip(outputs, first)
                        ],
                        max_abs_errors=[
                            float((x.float() - y.float()).abs().max())
                            for x, y in zip(outputs, expected)
                        ],
                    )
                )
print(
    json.dumps(
        dict(
            status="COMPLETE",
            source_identity=data["source_identity"],
            config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
            records=records,
            scope="Captured native HC operands only; no model or expert loading, numerical replay diagnostic, not TPS or model quality",
        ),
        indent=2,
    )
)
