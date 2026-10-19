"""One real FP8 matrix plus captured attention-shaped inputs; no model load.

The captured attention output is reshaped without reconstructing inverse RoPE.
This tests the projection operator on nonrandom activations, not full-model
semantics, logits or a claim that these are its original projection inputs.
"""

import json
from pathlib import Path
import time
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_dense import GroupedOutputProjection
from ds41_grouped_decode import GroupedDecode

report = dict(status="loading", scope=__doc__, cases=[])
p = Path("records/grouped-decode-real.json")


def save():
    p.write_text(json.dumps(report, indent=2) + "\n")


save()
checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
backend = None
try:
    with torch.inference_mode():
        torch.set_num_threads(32)
        case = torch.load(
            "cache/attention-replay-case.pt", map_location="cpu", weights_only=True
        )
        assert case["source_identity"] == checkpoint.metadata["source_identity"]
        prefix = "layers.36.attn.wo_a"
        started = time.monotonic()
        dense = checkpoint.linear(prefix, max_bytes=64 << 20)
        dense.ops.set_linear_kernel("fp4_integer_fp8_vector")
        grouped = GroupedOutputProjection(dense, 8)
        backend = GroupedDecode(128 << 20, ops=dense.ops, mode="autotune")
        report.update(
            source_identity=dense.source_identity,
            prefix=prefix,
            weight_info=checkpoint.info(prefix + ".weight"),
            loading_seconds=time.monotonic() - started,
        )
        for surface in ("before", "after"):
            for rows in (1, 5):
                x = (
                    case[surface][-1][:, -rows:]
                    .reshape(1, rows, 8, 4096)
                    .contiguous()
                    .cuda()
                )
                grouped.decode_executor = None
                reference = grouped(x)
                grouped.decode_executor = backend
                actual = grouped(x)
                delta = actual.float() - reference.float()
                nmse = float(
                    delta.square().sum()
                    / reference.float().square().sum().clamp_min(1e-30)
                )
                record = dict(
                    surface=surface,
                    rows=rows,
                    nmse=nmse,
                    exact_values=int((actual == reference).sum()),
                    values=actual.numel(),
                )
                report["cases"].append(record)
                save()
                print(json.dumps(record), flush=True)
                assert torch.isfinite(actual).all() and nmse < 1e-6
        report.update(status="component_pass", backend=backend.stats())
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
finally:
    if backend is not None:
        backend.close()
    checkpoint.close()
