"""Separate fixed-score top-k tie behavior from router projection replay."""

import argparse
import json
import torch
import torch.nn.functional as F
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--case", required=True)
a = p.parse_args()
data = torch.load(a.case, map_location="cpu", weights_only=True)
t = data["tensors"]
cfg = data["gate_config"]
x = t["gate:0:input:0"].cuda()
w = t["gate_weight"].cuda()
bias = t["gate_bias"].cuda()


def scores():
    v = F.linear(x.float(), w.float()) / cfg["gate_temp"]
    if cfg["score_func"] == "softmax":
        return v.softmax(-1)
    if cfg["score_func"] == "sigmoid":
        return v.sigmoid()
    return F.softplus(v).sqrt()


with torch.inference_mode():
    reference = scores()
    selection = reference + bias
    ranked, stable = selection.sort(dim=-1, descending=True, stable=True)
    k = cfg["topk"]
    stable = stable[:, :k]
    tied = (ranked[:, k - 1] == ranked[:, k]).nonzero().flatten().cpu().tolist()
    rows = []
    first = None
    for i in range(20):
        top = selection.topk(k, dim=-1)[1]
        deterministic = torch.argsort(selection, dim=-1, descending=True, stable=True)[
            :, :k
        ]
        if first is None:
            first = top.clone()
        rows.append(
            dict(
                iteration=i,
                topk_differences=int((top != first).sum()),
                selected_set_differences=int(
                    (top.sort(-1).values != first.sort(-1).values).sum()
                ),
                stable_differences=int((deterministic != stable).sum()),
                projection_differences=int((scores() != reference).sum()),
            )
        )
    print(
        json.dumps(
            dict(
                status="COMPLETE",
                source_identity=data["source_identity"],
                cutoff_tied_rows=tied,
                records=rows,
                scope="Fixed actual router operands/scores; no model loading, no quality or TPS claim",
            ),
            indent=2,
        )
    )
