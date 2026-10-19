"""Complete routed FFN: native/compact reference vs packed compiled execution."""

import json
import argparse
from pathlib import Path
import statistics
import time
import torch
from ds41_routed_wmma import RoutedWmma
from ds41_native import NativeOps
from ds41_gpu_experts import NativeExpertModule
from ds41_quantize import Fp2ExpertModule, ExpertQuantizer
from ds41_vendor import TransientFp4Projection

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--small-batches", action="store_true")
a = p.parse_args()
records = []
torch.manual_seed(4951017)
torch.set_num_threads(32)
backend = RoutedWmma(
    ops=NativeOps(linear_kernel="fp4_integer_fp8_vector"), compiled_pointwise=True
)
codec = ExpertQuantizer()
with torch.inference_mode():
    cases = (
        tuple(
            (bits, 2304, 5120, tokens, 8, 6) for bits in (4, 2, 0) for tokens in (2, 5)
        )
        if a.small_batches
        else (
            (4, 256, 128, 33, 4, 2),
            (2, 256, 128, 33, 4, 2),
            (4, 2304, 5120, 1024, 8, 2),
            (2, 2304, 5120, 1024, 8, 2),
            (4, 2304, 5120, 1, 8, 6),
            (0, 256, 128, 65, 8, 3),
            (0, 2304, 5120, 1024, 8, 2),
        )
    )
    for bits, inter, dim, tokens, experts, topk in cases:
        matrices = {name: [] for name in ("w1", "w3", "w2")}
        scales = {name: [] for name in matrices}
        reference = []
        for expert in range(experts):
            expert_bits = bits or (4 if expert % 2 else 2)
            values = {}
            for name, n, k in (
                ("w1", inter, dim),
                ("w3", inter, dim),
                ("w2", dim, inter),
            ):
                w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
                s = torch.full((n, k // 32), 124, dtype=torch.uint8)
                if expert_bits == 4:
                    w, s = w.cuda(), s.cuda()
                    values[name] = (w, s)
                else:
                    w = codec.quantize(w, s, workers=32).cuda()
                    s = None
                    values[name] = w
                matrices[name].append(w)
                scales[name].append(s)
            if expert_bits == 4:
                module = NativeExpertModule(values, backend.ops, "synthetic", limit=10)
                executor = TransientFp4Projection(512 << 20, grouped=False)
                for name in matrices:
                    getattr(module, name).transient_fp4 = executor
            else:
                module = Fp2ExpertModule(values, backend.ops, "synthetic", limit=10)
            reference.append(module)
        groups = []
        for group_bits in (bits,) if bits else (2, 4):
            active = [
                bits != 0 or (4 if e % 2 else 2) == group_bits for e in range(experts)
            ]
            groups.append(
                tuple(
                    backend.register(
                        [
                            w if active[e] else None
                            for e, w in enumerate(matrices[name])
                        ],
                        [s if active[e] else None for e, s in enumerate(scales[name])],
                        bits=group_bits,
                    )
                    for name in ("w1", "w3", "w2")
                )
            )
        x = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16) * 0.1
        indices = torch.rand(tokens, experts, device="cuda").topk(topk, dim=-1).indices
        routing = torch.randn(tokens, topk, device="cuda").softmax(-1)
        shared = torch.randn_like(x) * 0.01

        def oracle():
            output = torch.zeros_like(x, dtype=torch.float32)
            for e, module in enumerate(reference):
                row, slot = torch.where(indices == e)
                if len(row):
                    output[row] += module(x[row], routing[row, slot, None]).float()
            return (output + shared.float()).to(torch.bfloat16)

        def candidate():
            return backend.ffn_groups(
                groups, x, indices, routing, shared_fn=lambda: shared
            )

        expected = oracle()
        started = time.monotonic()
        actual = candidate()
        torch.cuda.synchronize()
        cold = time.monotonic() - started
        delta = actual.float() - expected.float()
        nmse = float(
            delta.square().sum() / expected.float().square().sum().clamp_min(1e-30)
        )
        record = dict(
            bits=bits,
            inter=inter,
            dim=dim,
            tokens=tokens,
            experts=experts,
            topk=topk,
            nmse=nmse,
            finite=bool(torch.isfinite(actual).all()),
            cold_compile_and_execution_seconds=cold,
        )
        print(json.dumps(record), flush=True)
        assert record["finite"] and nmse < 1e-4
        times = {}
        for label, fn in (
            ("current_resident_reference", oracle),
            ("packed_compiled", candidate),
        ):
            samples = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                replay = fn()
                torch.cuda.synchronize()
                samples.append(time.monotonic() - start)
            times[label] = statistics.median(samples)
            if label == "packed_compiled":
                assert torch.equal(replay, actual)
        record.update(
            seconds=times,
            speedup=times["current_resident_reference"] / times["packed_compiled"],
            packed_replay_exact=True,
        )
        records.append(record)
        Path(
            "records/routed-ffn-small.json"
            if a.small_batches
            else "records/routed-ffn-probe.json"
        ).write_text(
            json.dumps(
                dict(
                    scope="resident synthetic routed FFN including route preparation, quantization, compiled SwiGLU and ordered reduction; no disk/model/64K throughput or quality claim",
                    records=records,
                ),
                indent=2,
            )
            + "\n"
        )
