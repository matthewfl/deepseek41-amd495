"""Compare FP8 projections on identical real inputs; always execute native outputs."""

import argparse
import json
import math
import torch
from ds41_checkpoint import NativeLinear
from ds41_model import TargetRuntime
from ds41_vendor import DenseVendorCache
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
a = p.parse_args()
r = TargetRuntime(a.catalog, max_context=128, expert_budget=96 << 30)
cache = DenseVendorCache(12 << 30, grouped=True)
original = NativeLinear.forward
rows = []
names = {id(module): name for name, module in r.model.named_modules()}


def compare(module, x):
    reference = original(module, x)
    if module.bits != 8 or math.prod(x.shape[:-1]) < 32:
        return reference
    candidate = cache.linear(module, x)
    if candidate is None:
        rows.append(dict(module=names.get(id(module)), fallback=True))
        return reference
    error = candidate.float() - reference.float()
    different = int((candidate != reference).sum().item())
    rows.append(
        dict(
            module=names.get(id(module)),
            fallback=False,
            input_shape=list(x.shape),
            output_shape=list(reference.shape),
            different=different,
            elements=reference.numel(),
            finite=bool(torch.isfinite(candidate).all()),
            max_abs_error=float(error.abs().max()),
            nmse=float(
                error.square().sum() / reference.float().square().sum().clamp_min(1e-30)
            ),
        )
    )
    return reference


try:
    codec = TextCodec(a.source, max_context=128)
    question = (
        "Write a Python function that returns the larger of two integers."
        " This is for a careful introductory programming lesson. "
        "Keep the output readable, use conventional formatting, and avoid "
        "unnecessary commentary. The examples should be straightforward "
        "enough for a beginner to follow and check by hand."
    )
    ids = torch.tensor(
        [
            r.tokenizer.encode(
                codec.chat_prompt([dict(role="user", content=question)]),
                add_special_tokens=True,
            )
        ],
        device="cuda",
    )
    assert ids.shape[1] >= 32
    NativeLinear.forward = compare
    token, logits, _ = r.forward(ids)
    torch.cuda.synchronize()
    assert torch.isfinite(logits).all()
    print(
        json.dumps(
            dict(
                status="COMPLETE",
                source_identity=r.checkpoint.metadata["source_identity"],
                prompt_tokens=ids.shape[1],
                first_token=int(token.item()),
                comparisons=rows,
                cache=cache.stats(),
                scope="Native output is always returned; grouped dots compared on identical real per-node inputs; synchronization and doubled work invalidate TPS, not a quality or replay pass",
            ),
            indent=2,
        )
    )
finally:
    NativeLinear.forward = original
    cache.close()
    r.close()
