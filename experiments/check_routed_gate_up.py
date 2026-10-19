"""Isolated shared-input gate/up probe versus the unchanged packed library.

Random native FP4/E8 weights and resident native-QAT BF16 inputs, arbitrary top6
routes. No checkpoint/model IO, SwiGLU/down, model quality or TPS qualification.
"""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--output-tile", type=int, choices=(64, 128), default=128)
p.add_argument(
    "--smoke", action="store_true", help="only the17-token small-shape build/ABI check"
)
p.add_argument(
    "--small-released",
    action="store_true",
    help="released dimensions at1/5input positions",
)
a = p.parse_args()
if a.smoke and a.small_released:
    p.error("choose one shape screen")
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="setup",
    scope=__doc__,
    output_tile=a.output_tile,
    smoke=a.smoke,
    small_released=a.small_released,
    library_sha256=hashlib.sha256(
        Path("build/libds41_routed_gate_up_probe.so").read_bytes()
    ).hexdigest(),
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        old = RoutedWmma(ops=ops, fp4_decode="pair")
        new = RoutedWmma(
            ops=ops,
            fp4_decode="pair",
            library=Path("build/libds41_routed_gate_up_probe.so"),
        )
        project = new.library.ds41_routed_gate_up_pair
        project.argtypes = [C.c_void_p] * 11 + [C.c_int] * 6 + [C.c_void_p]
        project.restype = C.c_int
        shapes = (
            (1, 128, 128),
            (17, 128, 128),
            (129, 128, 128),
            (1366, 2304, 5120),
        )
        if a.small_released:
            shapes = ((1, 2304, 5120), (5, 2304, 5120))
        for tokens, n, k in shapes:
            if a.smoke and tokens != 17:
                continue
            projections = []
            for _ in range(2):
                weights = [
                    torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
                    for _ in range(8)
                ]
                scales = [
                    torch.randint(
                        113, 131, (n, k // 32), device="cuda", dtype=torch.uint8
                    )
                    for _ in range(8)
                ]
                projections.append(old.register(weights, scales, bits=4))
            x = old.quantized_input(
                torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16) * 0.1
            )
            indices = torch.rand(tokens, 8, device="cuda").topk(6, -1).indices
            for bn in (64, 128):
                routes = old.prepare(indices, 8, bn=bn)
                gate, up = projections
                expected = [old.linear(v, x, routes, divisor=6) for v in projections]
                for v, ref in zip(projections, expected):
                    assert torch.equal(
                        new.linear(v, x, routes, divisor=6), ref
                    ), "old specialization changed"
                storage = [
                    torch.full(
                        (tokens * 6 * n + 64,),
                        float("nan"),
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    for _ in range(2)
                ]
                actual = [s[:-64].view(tokens * 6, n) for s in storage]

                def shared():
                    ops._check(
                        project(
                            gate.pointers.data_ptr(),
                            gate.scale_pointers.data_ptr(),
                            up.pointers.data_ptr(),
                            up.scale_pointers.data_ptr(),
                            x.data_ptr(),
                            routes.tiles.data_ptr(),
                            routes.bounds.data_ptr(),
                            routes.order.data_ptr(),
                            actual[0].data_ptr(),
                            actual[1].data_ptr(),
                            routes.count.data_ptr(),
                            n,
                            k,
                            routes.max_tiles,
                            6,
                            bn,
                            a.output_tile,
                            new.stream,
                        )
                    )

                def separate():
                    for v, out in zip(projections, actual):
                        old.linear(v, x, routes, divisor=6, out=out)

                shared()
                torch.cuda.synchronize()
                assert all(torch.equal(v, r) for v, r in zip(actual, expected)), (
                    tokens,
                    bn,
                    "gate/up changed",
                )
                assert all(
                    bool(torch.isnan(s[-64:]).all()) for s in storage
                ), "output canary changed"
                timings = {}
                for label, call in (
                    ("separate", separate),
                    ("shared", shared),
                    ("shared_confirm", shared),
                    ("separate_confirm", separate),
                ):
                    gpu, wall = [], []
                    for _ in range(3):
                        torch.cuda.synchronize()
                        start, end = torch.cuda.Event(
                            enable_timing=True
                        ), torch.cuda.Event(enable_timing=True)
                        began = time.monotonic()
                        start.record()
                        call()
                        end.record()
                        end.synchronize()
                        gpu.append(start.elapsed_time(end))
                        wall.append((time.monotonic() - began) * 1000)
                    assert all(torch.equal(v, r) for v, r in zip(actual, expected))
                    timings[label] = dict(
                        gpu_ms=statistics.median(gpu), wall_ms=statistics.median(wall)
                    )
                case = dict(
                    tokens=tokens,
                    experts=8,
                    topk=6,
                    n=n,
                    k=k,
                    route_tile=bn,
                    exact=True,
                    old_specialization_exact=True,
                    canary_intact=True,
                    timings=timings,
                )
                report["cases"].append(case)
                save()
                print(json.dumps(case), flush=True)
        report["status"] = "component_pass"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
