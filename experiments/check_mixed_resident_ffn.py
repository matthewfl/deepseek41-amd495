"""One mixed native/compact routed FFN, raw codec oracles and graph replay."""

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import statistics
import torch
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--full-geometry", action="store_true")
a = p.parse_args()
torch.set_num_threads(32)
torch.manual_seed(495)
root = Path(__file__).resolve().parents[1]
codec = C.CDLL(
    "/home/llm-server/llama.cpp/build/amd495/cpu-dev/bin/libggml-base.so.0.26.0"
)
codec.ggml_quantize_init.argtypes = [C.c_int]
encoders = {}
decoders = {}
for kind, name in ((16, "iq2_xxs"), (10, "q2_K")):
    codec.ggml_quantize_init(kind)
    encode = getattr(codec, "quantize_" + name)
    encode.argtypes = [C.c_void_p, C.c_void_p, C.c_int64, C.c_int64, C.c_void_p]
    encode.restype = C.c_size_t
    decode = getattr(codec, "dequantize_row_" + name)
    decode.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
    encoders[kind] = encode
    decoders[kind] = decode
library_path = Path(
    os.environ.get(
        "DS41_MIXED_PROBE_LIBRARY", str(root / "build/libds41_mixed_ffn_probe_v2.so")
    )
)
lib = C.CDLL(str(library_path))


class Workspace(C.Structure):
    _fields_ = [
        (name, C.c_void_p)
        for name in (
            "q8_input",
            "q8_hidden",
            "gate",
            "up",
            "hidden",
            "routed",
            "native_activation",
            "native_hidden",
            "native_quantized",
            "native_output",
        )
    ]


fn = lib.ds41_mixed_ffn
fn.argtypes = (
    [C.c_void_p] * 6
    + [C.POINTER(Workspace)]
    + [C.c_int] * 4
    + [C.c_int64, C.c_float, C.c_void_p]
)
fn.restype = C.c_int
experts, routes = 6, 6
dim, inter = (5120, 2304) if a.full_geometry else (256, 256)
ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
native = []
compact = []
decoded = []
modules = []
for expert in range(experts):
    native_m = {}
    compact_m = {}
    decoded_m = {}
    for name, n, k, kind in (
        ("w1", inter, dim, 16),
        ("w3", inter, dim, 16),
        ("w2", dim, inter, 10),
    ):
        # Full geometry timings duplicate encoded row patterns into physically
        # distinct full-sized allocations, avoiding huge CPU conversion jobs.
        encoded_rows = 8 if a.full_geometry else n
        w = torch.randint(0, 256, (encoded_rows, k // 2), dtype=torch.uint8)
        scales = torch.full((encoded_rows, k // 32), 124, dtype=torch.uint8)
        codes = torch.stack((w & 15, w >> 4), -1).reshape(encoded_rows, k)
        source = (levels[codes.long()] * 0.125).contiguous()
        block_bytes = 66 if kind == 16 else 84
        payload = torch.empty(encoded_rows, k // 256, block_bytes, dtype=torch.uint8)
        importance = torch.ones(k)
        assert (
            encoders[kind](
                source.data_ptr(),
                payload.data_ptr(),
                encoded_rows,
                k,
                importance.data_ptr(),
            )
            == payload.numel()
        )
        matrix = torch.empty_like(source)
        for row in range(encoded_rows):
            decoders[kind](payload[row].data_ptr(), matrix[row].data_ptr(), k)
        if a.full_geometry:
            w = w.repeat((n + encoded_rows - 1) // encoded_rows, 1)[:n].contiguous()
            scales = scales.repeat((n + encoded_rows - 1) // encoded_rows, 1)[
                :n
            ].contiguous()
            payload = payload.repeat((n + encoded_rows - 1) // encoded_rows, 1, 1)[
                :n
            ].contiguous()
        native_m[name] = (w.cuda(), scales.cuda())
        compact_m[name] = payload.cuda()
        decoded_m[name] = (payload, matrix)
    native.append(native_m)
    compact.append(compact_m)
    decoded.append(decoded_m)
    modules.append(NativeExpertModule(native_m, ops, "synthetic", limit=10))


def quant_q8(x):
    blocks = x.reshape(-1, 32)
    d = blocks.abs().amax(-1) / 127
    q = torch.where(
        d[:, None] > 0,
        torch.floor((blocks / d[:, None]).abs() + 0.5) * blocks.sign(),
        0,
    ).to(torch.int32)
    return q, d.to(torch.float16).float()


def raw_projection(expert, name, x):
    payload, weight = decoded[expert][name]
    q, d8 = quant_q8(x)
    if name == "w2":
        return weight @ (q.float() * d8[:, None]).flatten()
    n, k = weight.shape
    value = torch.zeros(n)
    for block in range(k // 256):
        d = payload[:, block, :2].contiguous().view(torch.float16).float().flatten()
        for segment in range(8):
            start = 2 + segment * 8 + 4
            aux = payload[:, block, start : start + 4].to(torch.int64)
            word = aux[:, 0] | (aux[:, 1] << 8) | (aux[:, 2] << 16) | (aux[:, 3] << 24)
            ls = (word >> 27) | 1
            chunk = block * 8 + segment
            grid = torch.round(
                weight[:, chunk * 32 : (chunk + 1) * 32] / (d * ls / 8).unsqueeze(-1)
            ).to(torch.int64)
            dot = (grid * q[chunk]).sum(-1)
            value += d * d8[chunk] * torch.div(dot * ls, 8, rounding_mode="trunc")
    return value


buffers = [
    torch.empty(dim // 32, 36, dtype=torch.uint8, device="cuda"),
    torch.empty(routes * inter // 32, 36, dtype=torch.uint8, device="cuda"),
]
buffers += [torch.full((routes, inter), float("nan"), device="cuda") for _ in range(3)]
buffers += [
    torch.empty(6, routes, dtype=torch.uint64, device="cuda"),
    torch.empty(dim, dtype=torch.bfloat16, device="cuda"),
    torch.empty(routes, inter, dtype=torch.bfloat16, device="cuda"),
    torch.empty(routes, inter, dtype=torch.bfloat16, device="cuda"),
    torch.empty(routes, dim, dtype=torch.bfloat16, device="cuda"),
]
workspace = Workspace(*(b.data_ptr() for b in buffers))
x = torch.randn(dim, device="cuda") * 0.1
routing = torch.randn(routes, device="cuda").softmax(0)
output = torch.full((routes, dim + 7), 12345.0, device="cuda")
records = []
for hot in (0, 1, 6):
    formats = torch.tensor(
        [4 if e < hot else 16 for e in range(experts)], dtype=torch.uint8, device="cuda"
    )
    addresses = []
    for index in range(6):
        name = ("w1", "w3", "w2")[index % 3]
        addresses.append(
            [
                (
                    native[e][name][index // 3].data_ptr()
                    if e < hot
                    else (compact[e][name].data_ptr() if index < 3 else 0)
                )
                for e in range(experts)
            ]
        )
    pointers = torch.tensor(addresses, dtype=torch.uint64, device="cuda")
    for choices in ([5, 1, 3, 0, 4, 2], [0, 0, 1, 1, 5, 5]):
        ids = torch.tensor(choices, dtype=torch.int32, device="cuda")

        def invoke():
            status = fn(
                pointers.data_ptr(),
                formats.data_ptr(),
                ids.data_ptr(),
                x.data_ptr(),
                routing.data_ptr(),
                output.data_ptr(),
                C.byref(workspace),
                dim,
                inter,
                routes,
                experts,
                dim + 7,
                10,
                torch.cuda.current_stream().cuda_stream,
            )
            assert status == 0, status

        with torch.inference_mode():
            invoke()
            torch.cuda.synchronize()
            expected = output.clone()
            comparisons = []
            if not a.full_geometry:
                for slot, e in enumerate(choices):
                    if e < hot:
                        reference = (
                            modules[e](
                                x.to(torch.bfloat16).reshape(1, dim),
                                routing[slot].reshape(1, 1),
                            )
                            .float()
                            .flatten()
                        )
                    else:
                        gate = raw_projection(e, "w1", x.cpu()).clamp_max(10)
                        up = raw_projection(e, "w3", x.cpu()).clamp(-10, 10)
                        hidden = (gate / (1 + torch.exp(-gate))) * up
                        reference = (
                            raw_projection(e, "w2", hidden) * float(routing[slot])
                        ).cuda()
                    actual = output[slot, :dim]
                    nmse = float(
                        (actual - reference).square().sum()
                        / reference.square().sum().clamp_min(1e-30)
                    )
                    assert nmse < 1e-8, nmse
                    comparisons.append(
                        dict(
                            slot=slot,
                            expert=e,
                            native=e < hot,
                            nmse=nmse,
                            max_abs=float((actual - reference).abs().max()),
                        )
                    )
            assert bool(torch.isfinite(output).all())
            assert bool((output[:, dim:] == 12345).all())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                invoke()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(output, expected)
            timing = None
            if a.full_geometry and choices == [5, 1, 3, 0, 4, 2]:
                times = []
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                for _ in range(20):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    begin.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    times.append(begin.elapsed_time(end))
                timing = dict(
                    median_gpu_ms=statistics.median(times),
                    samples=times,
                    scope="full-shape resident synthetic patterned weights, graph replay; no end-to-end TPS",
                )
            records.append(
                dict(
                    hot_experts=hot,
                    ids=choices,
                    hip_graph_exact=True,
                    comparison=comparisons,
                    timing=timing,
                )
            )
print(
    json.dumps(
        dict(
            status="component_pass",
            full_geometry=a.full_geometry,
            dim=dim,
            inter=inter,
            codec_quality_approved=False,
            already_route_weighted=True,
            native_activation="BF16/FP8 block32, BF16 hidden and projection",
            cold_activation="F32/Q8_1 block32, F32 projections and hidden",
            routing_location="cold after down; native before down activation quantization",
            binary_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest(),
            cases=records,
        ),
        indent=2,
    )
)
