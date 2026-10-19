"""32K/top6 FFN: retiring consumed intermediates must preserve output and cut peak."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from ds41_native import NativeOps
from ds41_quantize import ExpertQuantizer
from ds41_routed_wmma import RoutedWmma

torch.set_num_threads(32)
torch.manual_seed(4951017)
revision = "16aa919"
source = subprocess.check_output(
    ["git", "show", revision + ":python/ds41_routed_wmma.py"], text=True
)
with tempfile.TemporaryDirectory(dir="cache") as directory, torch.inference_mode():
    path = Path(directory) / "before.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("ds41_routed_workspace_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    library = Path("build/libds41_routed_wmma_probe.so").resolve()
    ops = NativeOps(linear_kernel="fp4_integer_fp8_vector")
    before = module.RoutedWmma(ops=ops, library=library)
    after = RoutedWmma(ops=ops, library=library)
    codec = ExpertQuantizer()
    experts = 8
    topk = 6
    tokens = 32768
    dim = 5120
    inter = 2304
    matrices = {name: [] for name in ("w1", "w3", "w2")}
    for e in range(experts):
        for name, n, k in (("w1", inter, dim), ("w3", inter, dim), ("w2", dim, inter)):
            w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
            s = torch.full((n, k // 32), 124, dtype=torch.uint8)
            matrices[name].append(codec.quantize(w, s, workers=32).cuda())
    registrations = {
        id(b): tuple(b.register(matrices[name], bits=2) for name in ("w1", "w3", "w2"))
        for b in (before, after)
    }
    x = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.rand(tokens, experts, device="cuda").topk(topk, dim=-1).indices
    routing = torch.randn(tokens, topk, device="cuda").softmax(-1)

    def run(b):
        return b.ffn(*registrations[id(b)], x, indices, routing)

    for b in (before, after):
        warm = run(b)
        torch.cuda.synchronize()
        del warm
    peaks = {}
    outputs = []
    for label, b in (
        ("retained_intermediates", before),
        ("retired_intermediates", after),
    ):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = run(b)
        torch.cuda.synchronize()
        peaks[label] = torch.cuda.max_memory_allocated() - baseline
        outputs.append(output)
    assert torch.equal(
        *outputs
    ), "retiring intermediates changed result or stream lifetime"
    assert peaks["retired_intermediates"] < peaks["retained_intermediates"], peaks
    result = dict(
        status="PASS",
        tokens=tokens,
        topk=topk,
        experts=experts,
        dim=dim,
        inter=inter,
        bits=2,
        baseline_revision=revision,
        output_bit_exact=True,
        additional_torch_peak_bytes=peaks,
        peak_ratio=peaks["retired_intermediates"] / peaks["retained_intermediates"],
        scope="resident random32K/top6 complete FFN; source module at fixed prior revision vs early intermediate retirement; not full-model memory, quantization quality or TPS",
    )
    Path("records/routed-workspace.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
