"""Ordered HC backend: all row counts 1..128, exact source outputs and fallback."""

import json
import torch
import torch.nn.functional as F
from ds41_hc import OrderedHCProjection
from ds41_native import NativeOps

torch.backends.cuda.matmul.allow_tf32 = False
data = torch.load(
    "cache/layer36-native-controls.pt", map_location="cpu", weights_only=True
)
adapter = OrderedHCProjection(NativeOps())
checked = 0
with torch.inference_mode():
    for node in (0, 1):
        source = data["tensors"][f"hc_mixes:{node}:input:0"].cuda().flatten(2).float()
        weight = data["tensors"][f"hc_mixes:{node}:input:1"].cuda()
        extended = source.repeat(1, 3, 1)
        for rows in range(1, 129):
            value = extended[:, :rows].contiguous()
            expected = F.linear(value, weight)
            actual = adapter.linear(value, weight)
            assert actual is not None
            torch.cuda.synchronize()
            different = int(
                (actual.view(torch.int32) != expected.view(torch.int32)).sum()
            )
            if different:
                print(
                    json.dumps(
                        dict(status="FAIL", node=node, rows=rows, different=different)
                    ),
                    flush=True,
                )
                raise AssertionError("source projection differs")
            checked += 1
        assert adapter.linear(extended[:, :129].contiguous(), weight) is None
        unaligned = torch.empty(20480 + 1, device="cuda", dtype=torch.float32)[
            1:
        ].reshape(1, 1, 20480)
        assert adapter.linear(unaligned, weight) is None
        strided = torch.empty((1, 1, 40960), device="cuda", dtype=torch.float32)[
            ..., ::2
        ]
        assert adapter.linear(strided, weight) is None
        assert adapter.linear(source[:, :1], weight.to(torch.bfloat16)) is None
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        assert adapter.linear(source[:, :1], weight) is None
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
print(
    json.dumps(
        dict(
            status="PASS",
            checked_cases=checked,
            stats=adapter.stats(),
            oversized_unaligned_strided_and_dtype_fallbacks=True,
            scope="Two saved actual HC weight/input sets, every row count 1..128. Exact current-source BLAS outputs; not universal library/version equivalence or MTP/model acceptance.",
        ),
        indent=2,
    )
)
