"""No weights: validate source QAT across prefill/suffix/decode and view layouts."""

import argparse
import json
from pathlib import Path
import torch
from ds41_indexer_quantizer import CompiledIndexerQuantizer
from ds41_official_kernels import fp4_act_quant
from torch._dynamo.utils import counters

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
report = dict(status="running", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


try:
    torch.set_num_threads(32)
    torch.manual_seed(4951017)
    with torch.inference_mode():
        q = CompiledIndexerQuantizer()
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
        finite = bits.view(torch.bfloat16)
        finite = finite[torch.isfinite(finite)]
        cases = [
            ("all_finite_homogeneous", finite.repeat_interleave(32).reshape(-1, 128)),
            (
                "all_finite_mixed",
                finite[torch.randperm(finite.numel(), device="cuda")]
                .repeat(32)
                .reshape(-1, 128),
            ),
        ]
        for name, value in cases:
            expected, actual = value.clone(), value.clone()
            fp4_act_quant(expected, 32, True)
            result = q(actual, 32, True)
            assert result is actual
            assert torch.equal(
                actual.view(torch.int16), expected.view(torch.int16)
            ), name
            report["cases"].append(dict(case=name, exact=True))
            save()
        for seq in [65536, 32768, 2432, 2048, 1920, 1536, 1024, 512, 128, 5, 1]:
            for heads in [False, True]:
                shape = (1, seq, 32, 128) if heads else (1, seq, 128)
                # Full geometry with zeros is analytically exact and avoids
                # constructing multi-GB eager reference temporaries.
                x = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
                ptr = x.data_ptr()
                assert q(x, 32, True) is x and x.data_ptr() == ptr
                assert not bool(torch.count_nonzero(x))
                if seq <= 2432:
                    x.normal_()
                    expected = x.clone()
                    fp4_act_quant(expected, 32, True)
                    q(x, 32, True)
                    assert torch.equal(
                        x.view(torch.int16), expected.view(torch.int16)
                    ), shape
                report["cases"].append(dict(shape=shape, exact=True))
                save()
        # A strided view must keep reference in-place ownership, not mutate a copy.
        parent = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16)
        view = parent[..., ::2]
        expected = view.clone()
        fp4_act_quant(expected, 32, True)
        assert q(view, 32, True) is view
        assert torch.equal(view.view(torch.int16), expected.view(torch.int16))
        assert q.fallbacks == 1
        report["compiler_stats"] = dict(counters["stats"])
        assert counters["stats"]["unique_graphs"] <= 3
        report.update(
            status="component_pass", quantizer=q.stats(), strided_fallback_exact=True
        )
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
