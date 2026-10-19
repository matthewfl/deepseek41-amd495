"""Locate first native chunk-vs-sequential activation divergence."""

import argparse
import json
import torch
from ds41_model import TargetRuntime

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
r = TargetRuntime(a.catalog, max_context=128, expert_budget=48 << 30, mtp=True)
handles = []
try:
    prompt = torch.tensor(
        [r.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    known, _, features = r.forward(prompt)
    r.seed_draft(features)
    proposals, _, _ = r.draft(known, features[:, -1:].contiguous())
    inputs = proposals[:, :5].contiguous()
    transaction = r.begin_transaction()
    captures = {}

    def capture(name):
        def hook(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            captures.setdefault(name, []).append(value.detach().cpu().clone())

        return hook

    for index, layer in enumerate(r.model.layers):
        for name, child in [
            ("attention", layer.attn),
            ("ffn_norm", layer.ffn_norm),
            ("ffn", layer.ffn),
            ("layer", layer),
        ]:
            handles.append(child.register_forward_hook(capture(f"{index}.{name}")))
        if layer.engram is not None:
            handles.append(
                layer.engram.register_forward_hook(capture(f"{index}.engram"))
            )
    for index in range(5):
        r.forward(inputs[:, index : index + 1], r.position)
    expected = {name: torch.cat(values, dim=1) for name, values in captures.items()}
    captures.clear()
    r.rollback_transaction(transaction)
    r.forward(inputs, r.position, full_logits=True)
    rows = []
    for name, values in captures.items():
        actual = torch.cat(values, dim=1)
        reference = expected[name]
        error = actual.float() - reference.float()
        rows.append(
            dict(
                operator=name,
                exact=torch.equal(actual, reference),
                nmse=float(
                    error.square().sum()
                    / reference.float().square().sum().clamp_min(1e-30)
                ),
                max_abs=float(error.abs().max()),
                positions_nmse=[
                    float(
                        error[:, i].square().sum()
                        / reference[:, i].float().square().sum().clamp_min(1e-30)
                    )
                    for i in range(5)
                ],
            )
        )
    print(json.dumps(dict(rows=rows), indent=2), flush=True)
    r.rollback_transaction(transaction)
    r.commit_transaction(transaction)
finally:
    for handle in handles:
        handle.remove()
    r.close()
