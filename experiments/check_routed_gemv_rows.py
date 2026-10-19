"""Random resident mixed-format small GEMV batches versus sequential GEMV.

No checkpoint, KV state, expert IO, text quality or serving throughput claim.
"""

import json
from pathlib import Path
import time
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma
from ds41_routed_gemv import RoutedGemv

torch.set_num_threads(32)
torch.manual_seed(4951017)
began = time.monotonic()
base = RoutedWmma(ops=NativeOps(linear_kernel="fp4_integer_fp8_vector"))
gemv = RoutedGemv(base)
report = dict(status="running", scope=__doc__, cases=[])
path = Path("records/routed-gemv-rows.json")
try:
    with torch.inference_mode():
        dim, inter, experts, topk = 128, 256, 7, 3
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
                            0, 256, (n, k // 2), device="cuda", dtype=torch.uint8
                        )
                        s = torch.randint(
                            119, 124, (n, k // 32), device="cuda", dtype=torch.uint8
                        )
                    else:
                        w = torch.randint(
                            0, 256, (n, k // 32, 10), device="cuda", dtype=torch.uint8
                        )
                        w[..., 8:] = 0x24
                        s = None
                    matrices[name].append((w, s))

            def register(ids):
                groups = []
                for bits in sorted(set(formats[e] for e in ids)):
                    groups.append(
                        tuple(
                            base.register(
                                [
                                    matrices[name][e][0] if formats[e] == bits else None
                                    for e in ids
                                ],
                                [
                                    matrices[name][e][1] if formats[e] == bits else None
                                    for e in ids
                                ],
                                bits=bits,
                            )
                            for name in ("w1", "w3", "w2")
                        )
                    )
                return groups

            for tokens in (1, 2, 5, 16):
                for limit in (0.0, 10.0):
                    ids = [
                        torch.randperm(experts)[:topk].sort().values.tolist()
                        for _ in range(tokens)
                    ]
                    groups = register([e for row in ids for e in row])
                    rows = [register(row) for row in ids]
                    x = (
                        torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)
                        * 0.1
                    )
                    routing = torch.rand(
                        tokens, topk, device="cuda", dtype=torch.float32
                    )
                    shared = torch.randn_like(x) * 0.01
                    expected = torch.cat(
                        [
                            gemv.ffn(
                                rows[i],
                                x[i : i + 1],
                                routing[i],
                                limit=limit,
                                shared_fn=lambda i=i: shared[i : i + 1],
                            )
                            for i in range(tokens)
                        ]
                    )
                    actual = gemv.ffn_rows(
                        groups, x, routing, limit=limit, shared_fn=lambda: shared
                    )
                    assert torch.isfinite(actual).all() and torch.equal(
                        actual, expected
                    ), (mode, tokens, limit)
                    report["cases"].append(
                        dict(
                            mode=mode, tokens=tokens, limit=limit, sequential_exact=True
                        )
                    )
                    if mode == "mixed" and tokens == 5:
                        try:
                            gemv.ffn_rows(groups[:1], x, routing, limit=limit)
                        except ValueError as error:
                            assert "cover experts" in str(error)
                        else:
                            raise AssertionError("missing group accepted")
            try:
                gemv.ffn_rows(groups, x, routing[:, :2])
            except ValueError:
                pass
            else:
                raise AssertionError("wrong route count accepted")
        gate, up, _ = groups[0]
        output = torch.empty(
            len(gate.weights), inter, device="cuda", dtype=torch.bfloat16
        )
        status = gemv.glu_rows(
            gate.pointers.data_ptr(),
            up.pointers.data_ptr(),
            gate.scale_pointers.data_ptr(),
            up.scale_pointers.data_ptr(),
            x.data_ptr(),
            routing.data_ptr(),
            output.data_ptr(),
            inter,
            dim,
            len(gate.weights),
            gate.bits,
            1,
            10.0,
            base.stream,
        )
        assert status != 0, "invalid native stride accepted"
        torch.cuda.synchronize()
    report.update(
        invalid_native_stride_rejected=True,
        status="pass",
        seconds=time.monotonic() - began,
        missing_group_rejected=True,
        wrong_route_count_rejected=True,
    )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)
