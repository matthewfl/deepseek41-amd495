"""Isolate parallel F32 HC projection on captured inputs; no model loading."""

import json
from pathlib import Path
import time
import torch
from ds41_native import NativeOps
from ds41_hc import OrderedHCProjection


def parallel_dot(x, weight):
    return (x.unsqueeze(-2) * weight).sum(-1)


def main():
    torch.set_num_threads(32)
    data = torch.load(
        "cache/layer36-native-controls.pt", map_location="cpu", weights_only=True
    )
    ops = NativeOps()
    ordered = OrderedHCProjection(ops)
    compiled = torch.compile(
        parallel_dot,
        backend="inductor",
        fullgraph=True,
        dynamic=True,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )
    records = []
    with torch.inference_mode():
        for node in (0, 1):
            original = data["tensors"][f"hc_mixes:{node}:input:0"].cuda()
            weight = data["tensors"][f"hc_mixes:{node}:input:1"].cuda().contiguous()
            for rows in (1, 5, 55):
                x = original[:, :rows].flatten(2).float().contiguous()
                reference = ordered.linear(x, weight)
                for mode, call in (
                    ("ordered", lambda: ordered.linear(x, weight)),
                    ("native_parallel", lambda: ops.f32_linear(x, weight)),
                    ("compiled_parallel", lambda: compiled(x, weight)),
                ):
                    started = time.monotonic()
                    actual = call()
                    torch.cuda.synchronize()
                    cold = time.monotonic() - started
                    assert torch.isfinite(actual).all()
                    delta = actual - reference
                    record = dict(
                        node=node,
                        rows=rows,
                        mode=mode,
                        first_seconds=cold,
                        exact_values=int((actual == reference).sum()),
                        values=actual.numel(),
                        max_abs=float(delta.abs().max()),
                        nmse=float(
                            delta.square().sum()
                            / reference.square().sum().clamp_min(1e-30)
                        ),
                    )
                    for _ in range(3):
                        call()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    start.record()
                    for _ in range(30):
                        call()
                    end.record()
                    end.synchronize()
                    record["warm_gpu_region_ms"] = start.elapsed_time(end) / 30
                    assert record["nmse"] < 1e-9
                    records.append(record)
                    print(json.dumps(record), flush=True)
    Path("records/hc-parallel.json").write_text(
        json.dumps(
            dict(
                status="component_pass",
                cases=records,
                source_identity=data["source_identity"],
                scope=__doc__
                + " Nonordered candidates are not model-quality approved.",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
