"""Ordered F32 group accumulation must match explicit additions bitwise."""

import json
import torch
from ds41_native import NativeOps

ops = NativeOps()
torch.manual_seed(49532)
checked = 0
with torch.inference_mode():
    for groups in (1, 32, 72, 160):
        for rows in (1, 9):
            partials = torch.randn(groups, rows, 65, device="cuda")
            if groups >= 3:
                partials[0, 0] = 1e8
                partials[1, 0] = 1
                partials[2, 0] = -1e8
            expected = torch.zeros_like(partials[0])
            for value in partials.unbind(0):
                expected = expected + value
            expected = expected.to(torch.bfloat16)
            actual = ops.ordered_groups(partials)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                replay = ops.ordered_groups(partials)
            stream.synchronize()
            assert torch.equal(actual.view(torch.int16), replay.view(torch.int16))
            checked += actual.numel()
    for invalid in (
        torch.empty(0, 1, 1, device="cuda"),
        partials.half(),
        partials[:, :, ::2],
    ):
        try:
            ops.ordered_groups(invalid)
        except (ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("invalid reduction input accepted")
assert (
    ops.library.ds41_ordered_groups(
        partials.data_ptr(), partials.data_ptr(), 1 << 30, 1 << 30, 16, None
    )
    != 0
)
print(
    json.dumps(
        dict(
            status="PASS",
            exact_outputs=checked,
            cancellation_order=True,
            nondefault_stream=True,
            invalid_inputs_rejected=True,
        ),
        indent=2,
    ),
    flush=True,
)
