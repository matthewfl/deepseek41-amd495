"""Bounded routed FFN equivalence across FP4 decoders and route layouts."""

import json
from pathlib import Path
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma

torch.set_num_threads(32)
torch.manual_seed(4951017)
began = time.monotonic()
report = dict(status="running", scope=__doc__, cases=[])
path = Path("records/wmma-layout-variants.json")
try:
    with torch.inference_mode():
        ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
        variants = [
            (tile, decoder, RoutedWmma(ops=ops, route_tile=tile, fp4_decode=decoder))
            for decoder in ("scalar", "pair")
            for tile in (128, 256)
        ]
        experts, dim, inter = 7, 128, 256
        for mode in ("fp4", "fp2", "mixed"):
            formats = [
                4 if mode == "fp4" else 2 if mode == "fp2" else 2 if e % 2 else 4
                for e in range(experts)
            ]
            matrices = {name: [] for name in ("w1", "w3", "w2")}
            for e, bits in enumerate(formats):
                for name, n, k in (
                    ("w1", inter, dim),
                    ("w3", inter, dim),
                    ("w2", dim, inter),
                ):
                    if bits == 4:
                        w = torch.randint(
                            0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"
                        )
                        s = torch.randint(
                            119, 126, (n, k // 32), dtype=torch.uint8, device="cuda"
                        )
                    else:
                        w = torch.randint(
                            0, 256, (n, k // 32, 10), dtype=torch.uint8, device="cuda"
                        )
                        w[..., 8:] = 0x24
                        s = None
                    matrices[name].append((w, s))
            for tokens in (1, 5, 129, 513):
                x = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16) * 0.1
                indices = (
                    torch.rand(tokens, experts, device="cuda").topk(3, dim=-1).indices
                )
                routing = torch.rand(tokens, 3, device="cuda", dtype=torch.float32)
                shared = torch.randn_like(x) * 0.01
                expected = None
                for tile, decoder, backend in variants:
                    groups = []
                    for bits in sorted(set(formats)):
                        groups.append(
                            tuple(
                                backend.register(
                                    [
                                        (
                                            matrices[name][e][0]
                                            if formats[e] == bits
                                            else None
                                        )
                                        for e in range(experts)
                                    ],
                                    [
                                        (
                                            matrices[name][e][1]
                                            if formats[e] == bits
                                            else None
                                        )
                                        for e in range(experts)
                                    ],
                                    bits=bits,
                                )
                                for name in ("w1", "w3", "w2")
                            )
                        )
                    actual = backend.ffn_groups(
                        groups, x, indices, routing, shared=shared
                    )
                    if expected is None:
                        expected = actual.clone()
                    assert torch.isfinite(actual).all() and torch.equal(
                        actual, expected
                    ), (mode, tokens, tile, decoder)
                    report["cases"].append(
                        dict(
                            mode=mode,
                            tokens=tokens,
                            tile=tile,
                            decoder=decoder,
                            exact=True,
                        )
                    )
        torch.cuda.synchronize()
    report.update(status="pass", seconds=time.monotonic() - began)
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)
