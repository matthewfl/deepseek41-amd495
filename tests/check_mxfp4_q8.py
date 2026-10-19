"""MXFP4/Q8 candidate: integer oracle, native-FP8 error, and component timing."""

import ctypes
import json
import time
import torch
from ds41_native import NativeOps

ops = NativeOps()
pointer = ctypes.c_void_p
quant = ops.library.ds41_q8_activation
quant.argtypes = [pointer] * 3 + [ctypes.c_int, pointer]
quant.restype = ctypes.c_int
linear = ops.library.ds41_mxfp4_q8_linear
linear.argtypes = [pointer] * 5 + [ctypes.c_int] * 3 + [pointer]
linear.restype = ctypes.c_int
torch.manual_seed(41041)
stream = torch.cuda.current_stream().cuda_stream
rows = []
deadline = time.monotonic() + 600
for n, k, batch in (
    (19, 96, 1),
    (19, 96, 5),
    (2304, 5120, 1),
    (5120, 2304, 1),
    (2304, 5120, 5),
    (5120, 2304, 5),
):
    assert time.monotonic() < deadline
    x = torch.randn(batch, k, device="cuda", dtype=torch.bfloat16)
    if n == 19:
        x[0].zero_()
        if batch > 1:
            x[1] = torch.linspace(-127, 127, k, device="cuda").to(torch.bfloat16)
    q = torch.empty(batch, k, device="cuda", dtype=torch.int8)
    scales = torch.empty(batch, k // 32, device="cuda", dtype=torch.float32)
    w = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
    ws = torch.randint(120, 133, (n, k // 32), device="cuda", dtype=torch.uint8)
    y = torch.empty(batch, n, device="cuda", dtype=torch.bfloat16)
    fp8q, fp8s = ops.quantize(x)
    reference = ops.linear(fp8q, fp8s, w, ws, bits=4)
    reference_y = torch.empty_like(y)

    def prepare():
        ops._check(
            quant(
                x.data_ptr(), q.data_ptr(), scales.data_ptr(), batch * k // 32, stream
            )
        )

    def candidate():
        ops._check(
            linear(
                q.data_ptr(),
                scales.data_ptr(),
                w.data_ptr(),
                ws.data_ptr(),
                y.data_ptr(),
                batch,
                n,
                k,
                stream,
            )
        )

    def baseline():
        ops._check(
            ops.library.ds41_linear(
                fp8q.data_ptr(),
                fp8s.data_ptr(),
                w.data_ptr(),
                ws.data_ptr(),
                reference_y.data_ptr(),
                batch,
                n,
                k,
                4,
                stream,
            )
        )

    prepare()
    candidate()
    assert torch.equal(ops.fp4_q8(x, w, ws), y)
    if n == 19 and batch == 1:
        for invalid in (
            lambda: ops.fp4_q8(x.cpu(), w, ws),
            lambda: ops.fp4_q8(x.float(), w, ws),
            lambda: ops.fp4_q8(x, w, ws[:, :-1]),
            lambda: ops.fp4_q8(x, w.to(torch.int16), ws),
        ):
            try:
                invalid()
            except ValueError:
                pass
            else:
                raise AssertionError("invalid MXFP4/Q8 input accepted")
    maximum = x.float().reshape(batch, k // 32, 32).abs().amax(-1)
    # Torch's scalar F32 divide may multiply by a rounded reciprocal. Use a
    # separately rounded F64 quotient to check the scale's IEEE F32 division.
    expected_scale = torch.where(maximum > 0, (maximum.double() / 127).float(), 1.0)
    expected_q = (
        (x.float().reshape(batch, k // 32, 32) / expected_scale.unsqueeze(-1))
        .round()
        .to(torch.int8)
        .flatten(1)
    )
    assert torch.equal(q, expected_q) and torch.equal(scales, expected_scale), dict(
        n=n,
        k=k,
        batch=batch,
        q_differences=int((q != expected_q).sum()),
        scale_differences=int((scales != expected_scale).sum()),
        scale_max_abs=float((scales - expected_scale).abs().max()),
    )
    oracle_exact = None
    if n == 19:
        codes = torch.stack((w & 15, w >> 4), -1).flatten(1).long()
        table = torch.tensor(
            [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
            device="cuda",
            dtype=torch.int64,
        )
        weights = table[codes].reshape(n, k // 32, 32)
        dot = (
            expected_q.long().reshape(batch, 1, k // 32, 32) * weights.unsqueeze(0)
        ).sum(-1)
        factors = torch.ldexp(torch.ones_like(ws, dtype=torch.float32), ws.int() - 127)
        expected = (
            (dot.float() * (expected_scale.unsqueeze(1) * 0.5) * factors.unsqueeze(0))
            .sum(-1)
            .to(torch.bfloat16)
        )
        assert torch.equal(y, expected), (y - expected).abs().max().item()
        oracle_exact = True
    error = y.float() - reference.float()
    nmse = float(
        error.square().sum() / reference.float().square().sum().clamp_min(1e-30)
    )
    assert torch.isfinite(y).all()

    def measure(call):
        for _ in range(3):
            call()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        begin.record()
        for _ in range(30):
            call()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) / 30

    base_ms = measure(baseline)
    cand_ms = measure(candidate)
    quant_ms = measure(prepare)
    rows.append(
        dict(
            n=n,
            k=k,
            batch=batch,
            integer_oracle_exact=oracle_exact,
            fp8_reference_nmse=nmse,
            reference_ms=base_ms,
            candidate_ms=cand_ms,
            q8_prepare_ms=quant_ms,
            matvec_speedup=base_ms / cand_ms,
            conservative_speedup_including_q8_prepare=base_ms / (cand_ms + quant_ms),
        )
    )
print(
    json.dumps(
        dict(
            status="PASS",
            rows=rows,
            scope="Synthetic component candidate with original FP4 weights, changed Q8 activations and reduction order; no full-model quality or TPS qualification",
        ),
        indent=2,
    )
)
