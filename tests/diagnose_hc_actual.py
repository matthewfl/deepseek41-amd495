"""Compare compiled HC stages on actual released-model hidden states."""

import argparse
import json
import torch
from ds41_model import TargetRuntime
from ds41_compiled import CompiledMath

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
a = p.parse_args()
runtime = TargetRuntime(a.catalog, max_context=64, expert_budget=32 << 30)
math = CompiledMath()
records = []
original_mix = runtime.helpers.Block.hc_mixes
original_pre = runtime.helpers.Block.hc_pre
original_post = runtime.helpers.Block.hc_post


def compare(label, block, actual, expected, extra=None):
    values = []
    for got, ref in zip(
        actual if isinstance(actual, tuple) else (actual,),
        expected if isinstance(expected, tuple) else (expected,),
    ):
        error = got.float() - ref.float()
        values.append(
            {
                "max_abs": float(error.abs().max()),
                "nmse": float(
                    error.square().sum() / ref.float().square().sum().clamp_min(1e-30)
                ),
                "exact": int((got == ref).sum()),
                "values": got.numel(),
            }
        )
    records.append(
        {"stage": label, "layer": block.layer_id, "errors": values, **(extra or {})}
    )


def mix(block, x, fn, scale, base):
    ref = original_mix(block, x, fn, scale, base)
    actual = math.hc_mixes(
        x,
        fn,
        scale,
        base,
        block.norm_eps,
        block.hc_mult,
        block.hc_sinkhorn_iters,
        block.hc_eps,
    )
    compare(
        "mix",
        block,
        actual,
        ref,
        {"scale": scale.cpu().tolist(), "fn_max": float(fn.abs().max())},
    )
    return ref


def pre(block, x, weights):
    ref = original_pre(block, x, weights)
    actual = math.hc_pre(x, weights)
    compare("pre", block, actual, ref)
    return ref


def post(block, x, residual, weights, comb):
    ref = original_post(block, x, residual, weights, comb)
    actual = math.hc_post(x, residual, weights, comb)
    compare("post", block, actual, ref)
    return ref


runtime.helpers.Block.hc_mixes = mix
runtime.helpers.Block.hc_pre = pre
runtime.helpers.Block.hc_post = post
try:
    ids = torch.tensor(
        [runtime.tokenizer.encode("The capital of France is", add_special_tokens=True)],
        device="cuda",
    )
    output, _, _ = runtime.forward(ids)
    int(output.item())
    print(
        json.dumps(
            {
                "status": "DIAGNOSTIC",
                "token": int(output.item()),
                "records": records,
                "scope": "Stage-local errors on actual reference hidden states; returns reference stages to prevent accumulated drift",
            },
            indent=2,
        )
    )
finally:
    runtime.close()
