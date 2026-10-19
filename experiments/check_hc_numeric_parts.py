"""Saved actual HC inputs: separate projection and fused-normalization numerics."""

import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from ds41_compiled import hc_mixes, hc_mixes_packed, hc_packed4

data = torch.load(
    "cache/layer36-native-controls.pt", map_location="cpu", weights_only=True
)
config = json.loads(
    Path(
        "/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference/config.json"
    ).read_text()
)
torch.backends.cuda.matmul.allow_tf32 = False
common = {"triton.cudagraphs": False, "max_fusion_size": 4096}
strict = {
    **common,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
    "eager_numerics.disable_ftz": True,
}
default = torch.compile(
    hc_mixes_packed, backend="inductor", fullgraph=True, options=common
)
precise = torch.compile(
    hc_mixes_packed, backend="inductor", fullgraph=True, options=strict
)
split = torch.compile(hc_packed4, backend="inductor", fullgraph=True, options=strict)


def measure(call):
    for _ in range(3):
        call()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(20):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


records = []
with torch.inference_mode():
    for node in (0, 1):
        values = [
            data["tensors"][f"hc_mixes:{node}:input:{i}"].cuda() for i in range(4)
        ]
        for rows in (1, 55):
            x, fn, scale, base = values
            x = x[:, :rows].contiguous()
            args = (
                x,
                fn,
                scale,
                base,
                config["norm_eps"],
                4,
                config["hc_sinkhorn_iters"],
                config["hc_eps"],
            )

            def source_projection_split():
                value = x.flatten(2).float()
                normalization = torch.rsqrt(
                    value.square().mean(-1, keepdim=True) + config["norm_eps"]
                )
                mixes = F.linear(value, fn) * normalization
                return split(
                    mixes, scale, base, config["hc_eps"], config["hc_sinkhorn_iters"]
                )

            expected = hc_mixes(*args)
            for mode, call in (
                ("eager", lambda: hc_mixes(*args)),
                ("compiled_default", lambda: default(*args)),
                ("compiled_strict", lambda: precise(*args)),
                ("source_projection_strict_split", source_projection_split),
            ):
                started = time.monotonic()
                actual = call()
                torch.cuda.synchronize()
                first = time.monotonic() - started
                errors = []
                for a, b in zip(actual, expected):
                    assert torch.isfinite(a).all()
                    errors.append(
                        dict(
                            bitwise_differences=int(
                                (a.view(torch.int32) != b.view(torch.int32)).sum()
                            ),
                            elements=a.numel(),
                            max_abs=float((a - b).abs().max()),
                            nmse=float(
                                (a - b).square().sum()
                                / b.square().sum().clamp_min(1e-30)
                            ),
                        )
                    )
                record = dict(
                    node=node,
                    rows=rows,
                    mode=mode,
                    first_call_seconds=first,
                    gpu_ms=measure(call),
                    errors=errors,
                )
                records.append(record)
                print(json.dumps(dict(progress=record)), flush=True)
print(
    json.dumps(
        dict(
            status="SCREEN_COMPLETE",
            source_identity=data["source_identity"],
            records=records,
            strict_options=strict,
            scope="Saved layer-36 actual HC inputs, reference formula recomputed at each row shape. Component arithmetic and timing only; no model quality, serving integration or bitwise guarantee beyond tested cases.",
        ),
        indent=2,
    ),
    flush=True,
)
