"""Lazy expert-group FFN exactness/control screen, random resident weights.

No checkpoint IO or serving leases. The fixture retains all weights through GPU
completion, including injected iterator failures. Not an overlap/TPS claim.
"""

import argparse
import json
from pathlib import Path
import torch
from ds41_native import NativeOps
from ds41_routed_wmma import RoutedWmma

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("choose a new report")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    with torch.inference_mode():
        backend = RoutedWmma(
            ops=NativeOps(linear_kernel="fp4_integer_fp8_vector"), fp4_decode="pair"
        )
        for mixed, tokens, dim, inter in (
            (False, 1, 128, 128),
            (True, 5, 128, 128),
            (False, 33, 128, 128),
            (True, 129, 128, 128),
            (False, 1366, 5120, 2304),
        ):
            matrices = []
            for name, n, k in (
                ("w1", inter, dim),
                ("w3", inter, dim),
                ("w2", dim, inter),
            ):
                values = []
                for e in range(8):
                    bits = 2 if mixed and e % 2 else 4
                    if bits == 4:
                        w = torch.randint(
                            0, 256, (n, k // 2), device="cuda", dtype=torch.uint8
                        )
                        s = torch.full(
                            (n, k // 32), 124, device="cuda", dtype=torch.uint8
                        )
                    else:
                        w = torch.randint(
                            0, 256, (n, k // 32, 10), device="cuda", dtype=torch.uint8
                        )
                        w[..., 8:] = 0x24
                        s = None
                    values.append((w, s, bits))
                matrices.append(values)

            def group(ids, bits):
                return tuple(
                    backend.register(
                        tuple(v[0] if e in ids else None for e, v in enumerate(values)),
                        tuple(v[1] if e in ids else None for e, v in enumerate(values)),
                        bits=bits,
                    )
                    for values in matrices
                )

            complete, split = [], []
            for bits in (2, 4):
                ids = [e for e in range(8) if matrices[0][e][2] == bits]
                if ids:
                    complete.append(group(ids, bits))
                    split.extend(
                        group(ids[first : first + 2], bits)
                        for first in range(0, len(ids), 2)
                    )
            x = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16) * 0.1
            indices = torch.rand(tokens, 8, device="cuda").topk(6, -1).indices
            routing = torch.rand(tokens, 6, device="cuda").softmax(-1) * 1.5
            shared = torch.randn_like(x) * 0.01
            expected = backend.ffn_groups(complete, x, indices, routing, shared=shared)
            original = backend.linear
            submitted = []

            def traced(*args, **kwargs):
                submitted.append(args[0])
                return original(*args, **kwargs)

            backend.linear = traced
            selected = set(indices.cpu().flatten().tolist())

            def lazy():
                for projections in split:
                    before = len(submitted)
                    active = any(
                        e in selected and w is not None
                        for e, w in enumerate(projections[0].weights)
                    )
                    yield projections
                    assert len(submitted) == before + (
                        2 if active else 0
                    ), "iterator advanced before gate/up submission"

            actual = backend.ffn_stream(
                lazy(), x, indices, routing, experts=8, shared=shared
            )
            torch.cuda.synchronize()
            assert torch.equal(actual, expected), (
                mixed,
                tokens,
                "partition changed FFN",
            )
            backend.linear = original
            repeat = backend.ffn_stream(
                iter(split), x, indices, routing, experts=8, shared_fn=lambda: shared
            )
            torch.cuda.synchronize()
            assert torch.equal(repeat, expected)
            if tokens == 129:
                called = []

                def callback():
                    called.append(True)
                    return shared

                for bad in ([], split[:-1], [split[0], split[0]]):
                    try:
                        backend.ffn_stream(
                            iter(bad),
                            x,
                            indices,
                            routing,
                            experts=8,
                            shared_fn=callback,
                        )
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("invalid coverage accepted")
                    torch.cuda.synchronize()
                assert not called

                class InjectedFailure(Exception):
                    pass

                def failed():
                    yield split[0]
                    raise InjectedFailure("load failed after first submission")

                try:
                    backend.ffn_stream(
                        failed(), x, indices, routing, experts=8, shared_fn=callback
                    )
                except InjectedFailure:
                    pass
                else:
                    raise AssertionError("iterator failure swallowed")
                torch.cuda.synchronize()
                assert not called
                report["failure_paths"] = dict(
                    empty_missing_duplicate_rejected=True,
                    load_error_propagated=True,
                    shared_callback_not_called=True,
                    fixture_weights_retained_through_drain=True,
                )
            case = dict(
                mixed=mixed,
                tokens=tokens,
                dim=dim,
                inter=inter,
                groups=len(split),
                exact=True,
                repeat_exact=True,
                lazy_submission_verified=True,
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
