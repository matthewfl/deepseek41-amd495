"""Locate first reference replay drift across an intervening vendor pass."""

import argparse
import json
from pathlib import Path
import torch
from ds41_model import TargetRuntime
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--gate-case", type=Path)
a = p.parse_args()
r = TargetRuntime(
    a.catalog, max_context=128, expert_budget=96 << 30, deterministic_math=True
)
handles = []
try:
    prompt = TextCodec(a.source, max_context=128).chat_prompt(
        [
            dict(
                role="user",
                content="List the integers from 1 to 30, separated by commas.",
            )
        ]
    )
    ids = torch.tensor(
        [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
    )
    captures = {}
    gate_captures = []
    projection_captures = []
    if a.gate_case:
        gate = r.model.layers[36].ffn.gate

        def capture_gate(module, args, output):
            gate_captures.append(
                dict(
                    x=args[0].detach().cpu().clone(),
                    weights=output[0].detach().cpu().clone(),
                    indices=output[1].detach().cpu().clone(),
                )
            )

        def capture_projection(module, args, output):
            projection_captures.append(output.detach().cpu().clone())

        handles.append(gate.register_forward_hook(capture_gate))
        handles.append(gate.projection.register_forward_hook(capture_projection))

    def hook(name):
        def run(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            captures[name] = value.detach().cpu().clone()

        return run

    for i, layer in enumerate(r.model.layers):
        for name, child in [
            ("attn", layer.attn),
            ("attn_norm", layer.attn_norm),
            ("ffn_norm", layer.ffn_norm),
            ("shared", layer.ffn.shared_experts),
            ("gate", layer.ffn.gate),
            ("ffn", layer.ffn),
            ("layer", layer),
        ]:
            handles.append(child.register_forward_hook(hook(f"{i}.{name}")))
        if layer.engram is not None:
            handles.append(layer.engram.register_forward_hook(hook(f"{i}.engram")))
    r.forward(ids)
    original = captures.copy()
    captures.clear()
    r.reset()
    r.set_dense_vendor_budget(1 << 30)
    r.forward(ids)
    vendor = captures.copy()
    captures.clear()
    r.reset()
    r.set_dense_vendor_budget(0)
    r.forward(ids)
    if a.gate_case:
        a.gate_case.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                layer=36,
                captures=gate_captures,
                projections=projection_captures,
                source_identity=r.checkpoint.metadata["source_identity"],
            ),
            a.gate_case,
        )
    rows = []
    for name, actual in captures.items():
        reference = original[name]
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
            )
        )
    print(
        json.dumps(
            dict(
                reference_replay_exact=all(x["exact"] for x in rows),
                rows=rows,
                vendor_cache=r.dense_vendor.stats(),
                scope="Synchronized layer-hook diagnosis; instrumentation may alter execution scheduling",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    for handle in handles:
        handle.remove()
    r.close()
