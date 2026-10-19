"""Selected-expert fused decode FFN vs the best current native/compact adapters."""

import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_routed_gemv import RoutedGemv
from ds41_gpu_experts import NativeExpertModule
from ds41_quantize import ExpertQuantizer, Fp2ExpertModule

torch.set_num_threads(32)
torch.manual_seed(4951017)
base = RoutedWmma(ops=NativeOps(linear_kernel="fp4_integer_fp8_vector"))
backend = RoutedGemv(base)
codec = ExpertQuantizer()
records = []
with torch.inference_mode():
    for bits, dim, inter, experts in (
        (4, 128, 256, 1),
        (2, 128, 256, 4),
        (0, 128, 256, 6),
        (4, 5120, 2304, 6),
        (2, 5120, 2304, 6),
        (0, 5120, 2304, 6),
    ):
        matrices = {name: [] for name in ("w1", "w3", "w2")}
        scales = {name: [] for name in matrices}
        modules = []
        formats = [bits or (4 if e % 2 else 2) for e in range(experts)]
        for e in range(experts):
            values = {}
            for name, n, k in (
                ("w1", inter, dim),
                ("w3", inter, dim),
                ("w2", dim, inter),
            ):
                w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
                s = torch.full((n, k // 32), 124, dtype=torch.uint8)
                if formats[e] == 4:
                    w, s = w.cuda(), s.cuda()
                    values[name] = (w, s)
                else:
                    w = codec.quantize(w, s, workers=32).cuda()
                    s = None
                    values[name] = w
                matrices[name].append(w)
                scales[name].append(s)
            if formats[e] == 4:
                modules.append(
                    NativeExpertModule(values, base.ops, "synthetic", limit=10)
                )
            else:
                modules.append(Fp2ExpertModule(values, base.ops, "synthetic", limit=10))
        groups = []
        for fmt in sorted(set(formats)):
            active = [f == fmt for f in formats]
            groups.append(
                tuple(
                    base.register(
                        [
                            w if active[e] else None
                            for e, w in enumerate(matrices[name])
                        ],
                        [s if active[e] else None for e, s in enumerate(scales[name])],
                        bits=fmt,
                    )
                    for name in ("w1", "w3", "w2")
                )
            )
        x = torch.randn(1, dim, device="cuda", dtype=torch.bfloat16) * 0.1
        routing = torch.randn(experts, device="cuda").softmax(0)
        shared = torch.randn_like(x) * 0.01

        def reference():
            output = torch.zeros_like(x, dtype=torch.float32)
            for e, module in enumerate(modules):
                output += module(x, routing[e : e + 1].reshape(1, 1)).float()
            return (output + shared.float()).to(torch.bfloat16)

        def candidate():
            return backend.ffn(groups, x, routing, shared_fn=lambda: shared)

        expected = reference()
        actual = candidate()
        torch.cuda.synchronize()
        nmse = float(
            (actual.float() - expected.float()).square().sum()
            / expected.float().square().sum().clamp_min(1e-30)
        )
        record = dict(
            bits=bits,
            dim=dim,
            inter=inter,
            experts=experts,
            nmse=nmse,
            finite=bool(torch.isfinite(actual).all()),
        )
        print(json.dumps(record), flush=True)
        assert record["finite"] and nmse < 1e-4
        timing = {}
        for label, fn in (
            ("current_resident_reference", reference),
            ("selected_fused_gemv", candidate),
        ):
            samples = []
            for _ in range(5):
                torch.cuda.synchronize()
                started = time.monotonic()
                out = fn()
                torch.cuda.synchronize()
                samples.append(time.monotonic() - started)
            timing[label] = statistics.median(samples)
            if label == "selected_fused_gemv":
                assert torch.equal(actual, out)
        record.update(
            seconds=timing,
            speedup=timing["current_resident_reference"]
            / timing["selected_fused_gemv"],
            candidate_replay_exact=True,
        )
        records.append(record)
        Path("records/routed-gemv-probe.json").write_text(
            json.dumps(
                dict(
                    scope="resident synthetic selected-expert FFN; includes activation quant/decode, fused GLU, down and reduction; descriptor admission/disk/model/64K excluded",
                    records=records,
                ),
                indent=2,
            )
            + "\n"
        )
