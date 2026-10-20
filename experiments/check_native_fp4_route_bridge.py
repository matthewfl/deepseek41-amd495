"""Native FP4 hot FFN, GPU route IDs and canonical activation boundaries."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import torch
from ds41_native import NativeOps
from ds41_gpu_experts import NativeExpertModule
from ds41_checkpoint import NativeCheckpoint

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--real-expert", action="store_true")
a = p.parse_args()
torch.set_num_threads(32)
torch.manual_seed(495)
root = Path(__file__).resolve().parents[1]
library_path = root / "build/libds41_native_fp4_ffn_probe_v1.so"
library = C.CDLL(str(library_path))
fn = library.ds41_native_fp4_ffn
fn.argtypes = [C.c_void_p] * 11 + [C.c_int] * 4 + [C.c_int64, C.c_float, C.c_void_p]
fn.restype = C.c_int
ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
dim, inter, experts = (5120, 2304, 1) if a.real_expert else (128, 256, 3)
matrices = []
modules = []
checkpoint = NativeCheckpoint("cache/official-1017.sqlite") if a.real_expert else None
for expert in range(experts):
    source = {}
    for name, n, k in (("w1", inter, dim), ("w3", inter, dim), ("w2", dim, inter)):
        if checkpoint:
            prefix = f"layers.36.ffn.experts.76.{name}"
            w = checkpoint.tensor(prefix + ".weight", max_bytes=16 << 20)
            s = checkpoint.tensor(prefix + ".scale", max_bytes=16 << 20).view(
                torch.uint8
            )
        else:
            w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
            s = torch.full((n, k // 32), 124, dtype=torch.uint8, device="cuda")
        source[name] = (w, s)
    matrices.append(source)
    modules.append(NativeExpertModule(source, ops, "fixture", limit=10))
source_ptrs = torch.tensor(
    [
        [m[name][kind].data_ptr() for m in matrices]
        for kind in (0, 1)
        for name in ("w1", "w3", "w2")
    ],
    dtype=torch.uint64,
    device="cuda",
)
formats = torch.tensor(
    [4] if checkpoint else [4, 106, 4], dtype=torch.uint8, device="cuda"
)
ids = torch.tensor(
    [0] * 6 if checkpoint else [2, 1, 0, 2, 0, 1], dtype=torch.int32, device="cuda"
)
routing = torch.randn(6, device="cuda").softmax(0)
x = torch.randn(dim, device="cuda") * 0.1
output = torch.full((6, dim + 7), 12345.0, device="cuda")
routed = torch.empty(6, 6, dtype=torch.uint64, device="cuda")
activation = torch.empty(dim, dtype=torch.bfloat16, device="cuda")
hidden = torch.empty(6, inter, dtype=torch.bfloat16, device="cuda")
qh = torch.empty_like(hidden)
projected = torch.empty(6, dim, dtype=torch.bfloat16, device="cuda")
with torch.inference_mode():

    def invoke():
        status = fn(
            source_ptrs.data_ptr(),
            formats.data_ptr(),
            ids.data_ptr(),
            x.data_ptr(),
            routing.data_ptr(),
            output.data_ptr(),
            routed.data_ptr(),
            activation.data_ptr(),
            hidden.data_ptr(),
            qh.data_ptr(),
            projected.data_ptr(),
            dim,
            inter,
            6,
            experts,
            dim + 7,
            10,
            torch.cuda.current_stream().cuda_stream,
        )
        assert status == 0, status

    invoke()
    torch.cuda.synchronize()
    records = []
    for slot, expert in enumerate(ids.cpu().tolist()):
        if not checkpoint and expert == 1:
            assert bool((output[slot] == 12345).all())
            continue
        expected = (
            modules[expert](
                x.to(torch.bfloat16).reshape(1, dim), routing[slot].reshape(1, 1)
            )
            .float()
            .flatten()
        )
        actual = output[slot, :dim]
        nmse = float(
            (actual - expected).square().sum()
            / expected.square().sum().clamp_min(1e-30)
        )
        assert bool(torch.isfinite(actual).all())
        assert nmse < 1e-4, nmse
        assert bool((output[slot, dim:] == 12345).all())
        records.append(
            dict(
                slot=slot,
                expert=expert,
                nmse=nmse,
                max_abs=float((actual - expected).abs().max()),
                bf16_equal=int((actual == expected).sum()),
                values=dim,
            )
        )
    expected_graph_output = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output, expected_graph_output)
print(
    json.dumps(
        dict(
            status="component_pass",
            real_expert=a.real_expert,
            hip_graph_replay_exact=True,
            dim=dim,
            inter=inter,
            records=records,
            binary_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest(),
            scope="Native canonical FP4 bytes, BF16/FP8 activation boundaries, routing-before-down; flat-fold F32 reduction differs reference; no model TPS or IQ1 quality claim",
        ),
        indent=2,
    )
)
if checkpoint:
    checkpoint.close()
