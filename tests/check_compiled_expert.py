"""Actual Inductor compilation of a released expert, with no graph breaks."""

import argparse
import json
from pathlib import Path
import tempfile
import subprocess
import time
import torch
from ds41_store import NativeStore
from ds41_native import NativeOps
from ds41_torch_ops import CompilerOps
from ds41_gpu_experts import NativeExpertModule

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--probe", type=Path, required=True)
a = p.parse_args()
store = NativeStore(a.catalog)
cache = store.cache(18800640)
future = cache.request(("main", 0, 0))
expert = future.result()
future.close()
matrices = {
    name: (
        expert.part(name, "weight").tensor(device="cuda"),
        expert.part(name, "scale").tensor(device="cuda"),
    )
    for name in ("w1", "w2", "w3")
}
identity = expert.part("w1", "weight").metadata["source_identity"]
expert.close()
cache.set_budget(0)
eager = NativeExpertModule(matrices, NativeOps(), identity)
module = NativeExpertModule(matrices, CompilerOps(), identity)
compiled = torch.compile(
    module,
    backend="inductor",
    fullgraph=True,
    dynamic=False,
    options={"triton.cudagraphs": False},
)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    subprocess.run(
        [str(a.probe.resolve()), a.catalog, str(root)],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )

    def read(name):
        return torch.frombuffer(
            bytearray((root / name).read_bytes()), dtype=torch.bfloat16
        ).clone()

    x = read("input.bf16").reshape(1, 5120).cuda()
    routing = torch.tensor([[1.5]], device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        before = time.monotonic()
        actual = compiled(x, routing)
        torch.cuda.synchronize()
        compile_s = time.monotonic() - before
        expected = eager(x, routing)
        assert torch.equal(
            actual.cpu().flatten().view(torch.int16),
            read("output-2.bf16").view(torch.int16),
        )
        assert torch.equal(actual, expected)

        def measure(call):
            for _ in range(5):
                call()
            torch.cuda.synchronize()
            samples = []
            for _ in range(31):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                call()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            return sorted(samples)[15]

        eager_ms = measure(lambda: eager(x, routing))
        compiled_ms = measure(lambda: compiled(x, routing))
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profile:
            compiled(x, routing)
            torch.cuda.synchronize()
        profile.export_chrome_trace("records/compiled-expert-trace.json")
        gpu = [
            event
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        ]
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "source_identity": identity,
                    "backend": "inductor",
                    "fullgraph": True,
                    "cudagraphs": False,
                    "bf16_outputs_exact": 5120,
                    "compile_first_call_s": compile_s,
                    "eager_median_ms": eager_ms,
                    "compiled_median_ms": compiled_ms,
                    "speedup": eager_ms / compiled_ms,
                    "gpu_kernel_count": len(gpu),
                    "gpu_kernel_names": [e.name for e in gpu],
                    "scope": "One resident released expert, real fullgraph Inductor and GPU profile; excludes expert IO and full-model execution",
                },
                indent=2,
            )
        )
cache.close()
store.close()
