"""Screen the released RMSNorm equations for sequential/batched rounding changes.

No checkpoint weights, KV, model initialization, or compiler warmup required.
"""

import argparse
import json
import time
import types
from pathlib import Path
import torch
from ds41_model import attention_chunk

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--capture", type=Path)
parser.add_argument(
    "--report", type=Path, default=Path("records/rmsnorm-batch-screen.json")
)
args = parser.parse_args()
torch.set_num_threads(32)
torch.manual_seed(4951017)
started = time.monotonic()
report = {"scope": __doc__, "cases": [], "status": "running"}
with torch.inference_mode(), torch.device("cuda"):
    if args.capture:
        saved = torch.load(args.capture, map_location="cuda", weights_only=True)
        x, weight = saved["input"], saved["weight"]

        def replay(value):
            y = value.float()
            return (
                weight
                * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + saved["eps"]))
            ).to(value.dtype)

        sequential = torch.cat(
            [replay(x[:, i : i + 1]) for i in range(x.shape[1])], dim=1
        )

        class Norm:
            def forward(self, value):
                return replay(value)

        helpers = types.SimpleNamespace(
            RMSNorm=Norm,
            Block=type("Block", (), {"hc_mixes": lambda *args: None}),
            SharedAttentionRuntime=types.SimpleNamespace,
        )
        original = Norm.forward
        with attention_chunk(helpers, x.shape[1]):
            controlled = Norm().forward(x)
        assert Norm.forward is original
        assert torch.equal(
            controlled, sequential
        ), "row norm changed sequential arithmetic"
        report["capture"] = dict(
            row_control_exact=bool(torch.equal(controlled, saved["expected"])),
            operator=saved["operator"],
            inputs_exact=bool(torch.equal(x, saved["chunk_input"])),
            sequential_reproduced=bool(torch.equal(sequential, saved["expected"])),
            batch_reproduced=bool(
                torch.equal(replay(saved["chunk_input"]), saved["chunk_output"])
            ),
            sequential_vs_batch_nonexact=int((sequential != replay(x)).sum()),
        )
    for dim in (128, 5120):
        weight = torch.randn(dim, dtype=torch.bfloat16)

        def norm(x):
            y = x.float()
            return (
                weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-20))
            ).to(x.dtype)

        for case in range(16):
            x = torch.randn(1, 5, dim, dtype=torch.bfloat16) * (10 ** (case % 5 - 2))
            sequential = torch.cat([norm(x[:, i : i + 1]) for i in range(5)], dim=1)
            batched = norm(x)
            report["cases"].append(
                {
                    "dim": dim,
                    "case": case,
                    "nonexact_values": int((sequential != batched).sum()),
                    "finite": bool(torch.isfinite(batched).all()),
                }
            )
torch.cuda.synchronize()
report.update(
    status="complete",
    seconds=time.monotonic() - started,
    differing_cases=sum(c["nonexact_values"] > 0 for c in report["cases"]),
)
args.report.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "cases"}))
