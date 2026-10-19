"""Capture a bounded real sparse-attention replay case, without model weights."""

import argparse
import json
from pathlib import Path
import torch
import ds41_official_kernels as kernels
from ds41_model import TargetRuntime
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--case", type=Path, required=True)
a = p.parse_args()
original = kernels.sparse_attn
captures = []
rows = []
phase = 0
ordinal = 0
saved = False


def observe(q, kv, sink, indices, scale):
    global ordinal, saved
    output = original(q, kv, sink, indices, scale)
    values = [x.detach().cpu().clone() for x in (q, kv, sink, indices, output)]
    if phase == 0:
        captures.append(values)
    elif phase == 2:
        before = captures[ordinal]
        exact = [torch.equal(x, y) for x, y in zip(before, values)]
        rows.append(
            dict(
                call=ordinal,
                input_exact=all(exact[:4]),
                output_exact=exact[4],
                fields_exact=exact,
            )
        )
        if not all(exact) and not saved:
            a.case.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    before=before,
                    after=values,
                    scale=scale,
                    call=ordinal,
                    source_identity=r.checkpoint.metadata["source_identity"],
                ),
                a.case,
            )
            saved = True
    ordinal += 1
    return output


r = TargetRuntime(
    a.catalog, max_context=128, expert_budget=96 << 30, deterministic_math=True
)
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
    kernels.sparse_attn = observe
    for phase in range(3):
        ordinal = 0
        r.reset()
        r.set_dense_vendor_budget((1 << 30) if phase == 1 else 0)
        r.forward(ids)
        if phase == 2 and ordinal != len(captures):
            raise AssertionError("attention call count changed")
    print(
        json.dumps(
            dict(
                rows=rows,
                saved_case=saved,
                scope="Synchronized attention-boundary diagnostic; scheduling differs from uninstrumented execution",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    kernels.sparse_attn = original
    r.close()
