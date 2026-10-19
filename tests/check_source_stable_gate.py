"""Source projection and normalization with stable tie ordering on actual inputs."""

import argparse
import json
import torch
import torch.nn.functional as F
from ds41_dense import NativeGate

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--case", required=True)
a = p.parse_args()
data = torch.load(a.case, map_location="cpu", weights_only=True)
t = data["tensors"]
cfg = data["gate_config"]
base = torch.nn.Module()
base.register_buffer("weight", t["gate_weight"].cuda())
base.register_buffer("bias", t["gate_bias"].cuda())
base.bias_vl = None
for name, value in cfg.items():
    setattr(base, name, value)
x = t["gate:0:input:0"].cuda()
gate = NativeGate(base, source_projection=True, pairwise_normalization=False)
with torch.inference_mode():
    scores = F.linear(x.float(), base.weight.float()) / base.gate_temp
    if base.score_func == "softmax":
        scores = scores.softmax(-1)
    elif base.score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    selection = scores + base.bias
    ranked, indices = selection.sort(dim=-1, descending=True, stable=True)
    expected_indices = indices[:, : base.topk]
    expected = scores.gather(1, expected_indices)
    if base.norm_topk_prob and base.topk > 1:
        expected /= expected.sum(-1, keepdim=True) + 1e-20
    expected *= base.route_scale
    for _ in range(20):
        weights, indices = gate(x)
        assert torch.equal(indices, expected_indices)
        assert torch.equal(weights, expected)
    tied = ranked[:, base.topk - 1] == ranked[:, base.topk]
    old_weights = t["gate:0:output:0"].cuda()
    old_indices = t["gate:0:output:1"].cuda()
    old_order = old_indices.argsort(-1)
    new_order = indices.argsort(-1)
    assert torch.equal(
        old_indices.sort(-1).values[~tied], indices.sort(-1).values[~tied]
    )
    error = (weights.gather(1, new_order) - old_weights.gather(1, old_order))[
        ~tied
    ].abs()
    assert float(error.max()) < 1e-6
    print(
        json.dumps(
            dict(
                status="PASS",
                repeats=20,
                cutoff_tied_rows=int(tied.sum()),
                source_projection=True,
                source_normalization=True,
                non_cutoff_tie_expert_sets_match=True,
                maximum_aligned_weight_error=float(error.max()),
                scope="One actual captured router; stable tie semantics, not model quality or TPS",
            ),
            indent=2,
        )
    )
