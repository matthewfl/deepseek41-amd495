"""Locate a changed vendor projection and save a bounded isolated replay case."""

import argparse
import json
from pathlib import Path
import torch
from ds41_model import TargetRuntime
from ds41_checkpoint import NativeLinear
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--case", type=Path, required=True)
a = p.parse_args()
r = TargetRuntime(
    a.catalog,
    max_context=128,
    expert_budget=96 << 30,
    deterministic_math=True,
    dense_vendor_budget=24 << 30,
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
    names = {
        child: name
        for name, child in r.model.named_modules()
        if isinstance(child, NativeLinear)
    }
    first = {}
    rows = []
    phase = 0
    saved = False
    original = r.dense_vendor.linear

    def observe(dense, x, *, start=0, end=None):
        nonlocal_dummy = None
        global saved
        output = original(dense, x, start=start, end=end)
        key = (names[dense], start, end)
        if phase == 0:
            first[key] = (
                x.detach().cpu().clone(),
                None if output is None else output.detach().cpu().clone(),
            )
        elif key in first:
            before_x, before_y = first[key]
            actual_x = x.detach().cpu()
            input_exact = torch.equal(before_x, actual_x)
            actual_y = None if output is None else output.detach().cpu()
            output_exact = (before_y is None and actual_y is None) or (
                before_y is not None
                and actual_y is not None
                and torch.equal(before_y, actual_y)
            )
            if not input_exact or not output_exact:
                row = dict(
                    operator=key[0],
                    start=start,
                    end=end,
                    input_exact=input_exact,
                    output_exact=output_exact,
                    both_vendor=before_y is not None and actual_y is not None,
                )
                if row["both_vendor"]:
                    error = before_y.float() - actual_y.float()
                    row["output_nmse"] = float(
                        error.square().sum()
                        / before_y.float().square().sum().clamp_min(1e-30)
                    )
                rows.append(row)
                if not saved:
                    prefix = (
                        key[0].replace(".attn.base.", ".attn.").removesuffix(".dense")
                    )
                    # Save only bounded inputs/outputs and source identity, not
                    # whole model weights. The microprobe reloads one matrix.
                    torch.save(
                        dict(
                            prefix=prefix,
                            start=start,
                            end=end,
                            first_x=before_x,
                            second_x=actual_x.clone(),
                            first_y=before_y,
                            second_y=actual_y,
                            source_identity=r.checkpoint.metadata["source_identity"],
                        ),
                        a.case,
                    )
                    saved = True
        return output

    r.dense_vendor.linear = observe
    r.forward(ids)
    phase = 1
    r.reset()
    r.forward(ids)
    print(
        json.dumps(
            dict(
                changed=rows,
                captured_operators=len(first),
                isolated_case_saved=saved,
                cache=r.dense_vendor.stats(),
                scope="Synchronized projection observer; input changes can originate in preceding control arithmetic",
            ),
            indent=2,
        ),
        flush=True,
    )
finally:
    r.close()
