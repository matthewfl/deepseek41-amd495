"""HC graph fidelity, coefficient lifetime and replay timing; no model loading."""

import json
from pathlib import Path
import time
import torch
from ds41_hc_graph import GraphHCSplit
from ds41_official_kernels import hc_split_sinkhorn

torch.set_num_threads(32)
torch.manual_seed(4951017)
records = []
with torch.inference_mode():
    for hc, iters, eps in ((4, 20, 1e-6), (2, 4, 1e-6)):
        backend = GraphHCSplit()
        width = (2 + hc) * hc
        scale = torch.randn(3, device="cuda")
        base = torch.randn(width, device="cuda")
        mixes = torch.randn(1, 1, width, device="cuda")
        first = backend(mixes, scale, base, hc, iters, eps)
        snapshots = tuple(x.clone() for x in first)
        for step in range(8):
            mixes.normal_()
            scale.normal_()
            base.normal_()
            expected = hc_split_sinkhorn(mixes, scale, base, hc, iters, eps)
            actual = backend(mixes, scale, base, hc, iters, eps)
            assert all(torch.equal(a, b) for a, b in zip(expected, actual))
            assert all(torch.equal(a, b) for a, b in zip(first, snapshots))
        times = {}
        for name, call in (
            ("eager", lambda: hc_split_sinkhorn(mixes, scale, base, hc, iters, eps)),
            ("graph", lambda: backend(mixes, scale, base, hc, iters, eps)),
        ):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            wall = time.monotonic()
            start.record()
            for _ in range(50):
                output = call()
            end.record()
            end.synchronize()
            times[name] = dict(
                wall_ms=(time.monotonic() - wall) * 1000 / 50,
                gpu_region_ms=start.elapsed_time(end) / 50,
            )
        # Prefill fallback must retain the original equations.
        large = torch.randn(1, 17, width, device="cuda")
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                hc_split_sinkhorn(large, scale, base, hc, iters, eps),
                backend(large, scale, base, hc, iters, eps),
            )
        )
        records.append(
            dict(
                hc=hc,
                iters=iters,
                exact=True,
                old_outputs_preserved=True,
                timings=times,
                stats=backend.stats(),
            )
        )
        print(json.dumps(records[-1]), flush=True)
Path("records/hc-graph.json").write_text(
    json.dumps(dict(status="pass", scope=__doc__, cases=records), indent=2) + "\n"
)
