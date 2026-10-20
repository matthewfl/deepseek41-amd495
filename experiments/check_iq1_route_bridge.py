"""Existing ggml IQ1_S codec/dot bridge: routing, strides and scalar oracle."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import torch

torch.set_num_threads(32)
torch.manual_seed(495)
root = Path(__file__).resolve().parents[1]
codec_path = Path(
    "/home/llm-server/llama.cpp/build/amd495/cpu-dev/bin/libggml-base.so.0.26.0"
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--columns", type=int, default=512, choices=(512, 2304, 5120))
parser.add_argument("--benchmark", action="store_true")
parser.add_argument("--bootstrap", action="store_true")
parser.add_argument("--codec", choices=("iq1_s", "iq2_xxs", "q2_k"), default="iq1_s")
args = parser.parse_args()
format_code = {"iq1_s": 1, "iq2_xxs": 16, "q2_k": 10}[args.codec]
block_bytes = {1: 50, 16: 66, 10: 84}[format_code]
codec = ctypes.CDLL(str(codec_path))
codec.ggml_quantize_init.argtypes = [ctypes.c_int]
codec.ggml_quantize_init(19 if format_code == 1 else format_code)
codec_symbol = "q2_K" if args.codec == "q2_k" else args.codec
encode = getattr(codec, "quantize_" + codec_symbol)
decode = getattr(codec, "dequantize_row_" + codec_symbol)
encode.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
]
encode.restype = ctypes.c_size_t
decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
lib_path = Path(
    os.environ.get(
        "DS41_IQ_PROBE_LIBRARY", str(root / "build/libds41_iq_projection_probe_v3.so")
    )
)
lib = ctypes.CDLL(str(lib_path))
fn = {
    1: lib.ds41_iq1_projection,
    16: lib.ds41_iq2_projection,
    10: lib.ds41_q2_k_projection,
}[format_code]
fn.argtypes = (
    [ctypes.c_void_p] * 6
    + [ctypes.c_int] * 5
    + [ctypes.c_int64] * 2
    + [ctypes.c_void_p]
)
fn.restype = ctypes.c_int
rows, columns, experts = 9, args.columns, 3
payloads, decoded = [], []
bootstrap = None
if args.bootstrap:
    from ds41_compact_gguf import CompactHeader

    bootstrap = CompactHeader(
        "/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf"
    )
    projection = "gate" if args.codec == "iq2_xxs" else "down"
    tensor = bootstrap.tensors[f"blk.36.ffn_{projection}_exps.weight"]
    assert tensor["type"] == format_code and tensor["shape"][0] == columns
for expert in range(experts):
    source = torch.randn(rows, columns)
    importance = torch.ones(columns)
    payload = torch.empty(rows, columns // 256, block_bytes, dtype=torch.uint8)
    if bootstrap:
        expert_bytes = tensor["shape"][0] * tensor["shape"][1] // 256 * block_bytes
        offset = bootstrap.data_start + tensor["offset"] + (76 + expert) * expert_bytes
        data = os.pread(bootstrap.f.fileno(), payload.numel(), offset)
        assert len(data) == payload.numel()
        payload = torch.frombuffer(bytearray(data), dtype=torch.uint8).reshape_as(
            payload
        )
    else:
        size = encode(
            source.data_ptr(), payload.data_ptr(), rows, columns, importance.data_ptr()
        )
        assert size == payload.numel()
    reference = torch.empty_like(source)
    for row in range(rows):
        decode(payload[row].data_ptr(), reference[row].data_ptr(), columns)
    payloads.append(payload)
    decoded.append(reference)


def oracle(expert, x, qbytes):
    qblocks = qbytes.reshape(columns // 32, 36)
    ds = qblocks[:, :4].contiguous().view(torch.float16).float()
    q = qblocks[:, 4:].contiguous().view(torch.int8).float()
    if format_code == 16:
        value = torch.zeros(rows)
        p = payloads[expert]
        for block in range(columns // 256):
            d = p[:, block, :2].contiguous().view(torch.float16).float().flatten()
            for segment in range(8):
                start = 2 + segment * 8 + 4
                aux = p[:, block, start : start + 4].to(torch.int64)
                aux32 = (
                    aux[:, 0] | (aux[:, 1] << 8) | (aux[:, 2] << 16) | (aux[:, 3] << 24)
                )
                ls = (aux32 >> 27) | 1
                chunk = block * 8 + segment
                weight = decoded[expert][:, chunk * 32 : (chunk + 1) * 32]
                grid = torch.round(weight / (d * ls / 8).unsqueeze(-1)).to(torch.int64)
                dot = (grid * q[chunk].to(torch.int64)).sum(-1)
                truncated = torch.div(dot * ls, 8, rounding_mode="trunc")
                value += d * ds[chunk, 0] * truncated
        return value
    reconstructed = (q * ds[:, :1]).reshape(columns)
    value = decoded[expert] @ reconstructed
    if format_code == 10:
        return value
    p = payloads[expert]
    for block in range(columns // 256):
        d = p[:, block, :2].contiguous().view(torch.float16).float().flatten()
        qh = p[:, block, 34:].contiguous().view(torch.uint16).to(torch.int32)
        for half in range(8):
            scale = d * (((qh[:, half] >> 11) & 14) + 1)
            delta = -0.875 - ((qh[:, half] >> 15) & 1) * 0.25
            chunk = block * 8 + half
            correction = ds[chunk, 1] - ds[chunk, 0] * q[chunk].sum()
            value += scale * delta * correction
    return value


gpu_payloads = [p.cuda() for p in payloads]
pointers = torch.tensor(
    [p.data_ptr() for p in gpu_payloads], dtype=torch.uint64, device="cuda"
)
formats = torch.tensor(
    [format_code, 106, format_code], dtype=torch.uint8, device="cuda"
)
ids = torch.tensor([2, 1, 0, 2, 0, 1], dtype=torch.int32, device="cuda")
records = []
for input_rows in (1, 6):
    stride = columns + 11
    inputs = torch.randn(input_rows, stride, device="cuda")
    scratch = torch.empty(
        input_rows, columns // 32, 36, dtype=torch.uint8, device="cuda"
    )
    output = torch.full((6, rows + 7), 12345.0, device="cuda")
    status = fn(
        pointers.data_ptr(),
        formats.data_ptr(),
        ids.data_ptr(),
        inputs.data_ptr(),
        scratch.data_ptr(),
        output.data_ptr(),
        columns,
        rows,
        6,
        input_rows,
        experts,
        stride,
        rows + 7,
        torch.cuda.current_stream().cuda_stream,
    )
    assert status == 0, status
    torch.cuda.synchronize()
    actual = output.cpu()
    qbytes = scratch.cpu()
    max_abs = 0.0
    for slot, expert in enumerate(ids.cpu().tolist()):
        if expert == 1:
            assert (actual[slot] == 12345).all()
            continue
        expected = oracle(
            expert, inputs[slot % input_rows, :columns].cpu(), qbytes[slot % input_rows]
        )
        error = float((actual[slot, :rows] - expected).abs().max())
        max_abs = max(max_abs, error)
        assert torch.allclose(actual[slot, :rows], expected, atol=2e-4, rtol=2e-5), (
            actual[slot, :rows],
            expected,
        )
        assert (actual[slot, rows:] == 12345).all()
    records.append(
        dict(
            input_rows=input_rows,
            max_abs=max_abs,
            skipped_format_preserved=True,
            padded_output_preserved=True,
        )
    )
timings = None
if args.benchmark:
    assert columns in (2304, 5120)
    import statistics

    bench_rows = 2304 if columns == 5120 else 5120
    # Duplicate encoded row patterns into full distinct allocations. No giant
    # matrix encoding/model read is needed to time realistic resident byte use.
    bench_payloads = [
        payloads[e % experts]
        .repeat((bench_rows + rows - 1) // rows, 1, 1)[:bench_rows]
        .contiguous()
        .cuda()
        for e in range(6)
    ]
    bench_ptrs = torch.tensor(
        [p.data_ptr() for p in bench_payloads], dtype=torch.uint64, device="cuda"
    )
    bench_formats = torch.full((6,), format_code, dtype=torch.uint8, device="cuda")
    bench_ids = torch.arange(6, dtype=torch.int32, device="cuda")
    bench_input_rows = 1 if columns == 5120 else 6
    bench_input = torch.randn(bench_input_rows, columns, device="cuda")
    bench_output = torch.empty(6, bench_rows, device="cuda")
    bench_scratch = torch.empty(
        bench_input_rows, columns // 32, 36, dtype=torch.uint8, device="cuda"
    )

    def run_bench():
        status = fn(
            bench_ptrs.data_ptr(),
            bench_formats.data_ptr(),
            bench_ids.data_ptr(),
            bench_input.data_ptr(),
            bench_scratch.data_ptr(),
            bench_output.data_ptr(),
            columns,
            bench_rows,
            6,
            bench_input_rows,
            6,
            columns,
            bench_rows,
            torch.cuda.current_stream().cuda_stream,
        )
        assert status == 0

    for _ in range(5):
        run_bench()
    torch.cuda.synchronize()
    elapsed = []
    for _ in range(30):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        begin.record()
        run_bench()
        end.record()
        end.synchronize()
        elapsed.append(begin.elapsed_time(end))
    timings = dict(
        rows=bench_rows,
        columns=columns,
        routes=6,
        input_rows=bench_input_rows,
        payload_bytes=sum(p.numel() for p in bench_payloads),
        median_gpu_ms=statistics.median(elapsed),
        min_gpu_ms=min(elapsed),
        max_gpu_ms=max(elapsed),
        samples=elapsed,
        scope="resident synthetic row-pattern allocations; quantization+GEMV; no model/TPS claim",
    )
print(
    json.dumps(
        dict(
            status="component_pass",
            codec="ggml_" + args.codec,
            quality_approved=False,
            real_checkpoint_slice=bool(bootstrap),
            payload_sha256=[
                hashlib.sha256(bytes(p.flatten().tolist())).hexdigest()
                for p in payloads
            ],
            binary_sha256=hashlib.sha256(lib_path.read_bytes()).hexdigest(),
            codec_library_sha256=hashlib.sha256(codec_path.read_bytes()).hexdigest(),
            scope="Synthetic codec projection only; no model quality, latency, or full checkpoint claim",
            cases=records,
            timings=timings,
        ),
        indent=2,
    )
)

if bootstrap:
    bootstrap.close()
