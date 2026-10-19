"""Checked FP4 expansion: every nibble, finite scale range, stream and cap."""

import json
import torch
from ds41_native import NativeOps

ops = NativeOps()
with torch.inference_mode():
    packed = (
        torch.arange(256, device="cuda", dtype=torch.int32)
        .to(torch.uint8)
        .repeat(253, 1)
    )
    scales = (
        torch.arange(253, device="cuda", dtype=torch.uint8)[:, None]
        .expand(-1, 16)
        .contiguous()
    )
    limit = packed.numel() * 4 + 4
    output = ops.expand_fp4_bf16(packed, scales, max_bytes=limit)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    factor = torch.ldexp(
        torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
    )
    expected = (
        table[codes.long()].reshape(253, 16, 32) * factor.unsqueeze(-1)
    ).reshape_as(output)
    assert torch.equal(output.float(), expected)
    assert torch.equal(
        output.view(torch.int16), expected.to(torch.bfloat16).view(torch.int16)
    )
    for code, scale in ((0x77, 254), (0, 255)):
        assert (
            ops.expand_fp4_bf16(
                torch.full((3, 16), code, dtype=torch.uint8, device="cuda"),
                torch.full((3, 1), scale, dtype=torch.uint8, device="cuda"),
                max_bytes=196,
            )
            is None
        )
    try:
        ops.expand_fp4_bf16(packed, scales, max_bytes=limit - 1)
    except MemoryError:
        pass
    else:
        raise AssertionError("workspace admission cap ignored")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        replay = ops.expand_fp4_bf16(packed, scales, max_bytes=limit)
    stream.synchronize()
    assert torch.equal(output.view(torch.int16), replay.view(torch.int16))
print(
    json.dumps(
        dict(
            status="PASS",
            elements=output.numel(),
            bitwise_oracle=True,
            scales_tested=253,
            signed_zero=True,
            rejection=True,
            nondefault_stream=True,
            workspace_cap=True,
        ),
        indent=2,
    ),
    flush=True,
)
