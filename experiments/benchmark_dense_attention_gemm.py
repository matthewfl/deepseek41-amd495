"""Resident BF16 attention GEMMs: vendor versus forced Inductor/Triton.

Random tensors isolate GEMM only, not source FP8 expansion/QAT, projection
adapter, model numerics or TPS. BF16 inputs/outputs, full accumulation requested.
"""

import argparse
import ast
import hashlib
from collections import Counter
import json
from pathlib import Path
import statistics
import time
import torch
from ds41_vendor import vendor_math

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(status="setup", scope=__doc__, cases=[])


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()


def compiler_manifest(b, m, n, k):
    from torch._inductor.codecache import PyCodeCache

    found = {}
    for module in PyCodeCache.modules:
        path = Path(getattr(module, "__file__", ""))
        if not path.is_file():
            continue
        source = path.read_text()
        if "async_compile.triton" not in source:
            continue
        tree = ast.parse(source)
        shapes = []
        kernels = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "assert_size_stride":
                try:
                    shapes.append(tuple(ast.literal_eval(node.args[1])))
                except (ValueError, TypeError):
                    pass
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "triton"
                and len(node.args) >= 2
            ):
                try:
                    kernels[ast.literal_eval(node.args[0])] = hashlib.sha256(
                        ast.literal_eval(node.args[1]).encode()
                    ).hexdigest()
                except (ValueError, TypeError):
                    pass
        if not Counter([(b, m, k), (b, n, k)]) <= Counter(shapes):
            continue
        launched = [
            node.func.value.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in kernels
        ]
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "extern_kernels"
            and node.func.attr in ("mm", "bmm", "addmm", "_scaled_mm")
            for node in ast.walk(tree)
        ):
            raise RuntimeError("external GEMM in forced Triton wrapper")
        if not any("bmm" in name for name in launched):
            continue
        manifest = {name: kernels[name] for name in launched}
        key = json.dumps(manifest, sort_keys=True)
        found[key] = manifest
    if len(found) != 1:
        raise RuntimeError(
            ("ambiguous/missing selected Triton wrapper", b, m, n, k, len(found))
        )
    return next(iter(found.values()))


def project(x, w):
    return torch.bmm(x, w.transpose(1, 2))


compiled = torch.compile(
    project,
    fullgraph=True,
    dynamic=False,
    options={
        "max_autotune": True,
        "max_autotune_gemm_backends": "TRITON",
        "autotune_fallback_to_aten": False,
        "triton.cudagraphs": False,
    },
)
try:
    with torch.inference_mode(), vendor_math():
        for label, b, m, n, k in (
            ("wq_b", 1, 2048, 32768, 1280),
            ("wo_b", 1, 2048, 5120, 8192),
            ("wo_a", 8, 2048, 1024, 4096),
        ):
            x = torch.randn(b, m, k, device="cuda", dtype=torch.bfloat16) * 0.1
            w = torch.randn(b, n, k, device="cuda", dtype=torch.bfloat16) * 0.1
            expected = project(x, w)
            report.update(status="compiling", projection=label)
            save()
            began = time.monotonic()
            actual = compiled(x, w)
            torch.cuda.synchronize()
            prepare = time.monotonic() - began
            delta = actual.float() - expected.float()
            nmse = float(
                delta.square().sum() / expected.float().square().sum().clamp_min(1e-30)
            )
            record = dict(
                compiled_kernels=compiler_manifest(b, m, n, k),
                projection=label,
                b=b,
                m=m,
                n=n,
                k=k,
                compile_and_first_seconds=prepare,
                nmse_vs_vendor=nmse,
                bit_exact=torch.equal(
                    actual.view(torch.int16), expected.view(torch.int16)
                ),
                modes={},
            )
            assert torch.isfinite(actual).all() and nmse < 1e-6, record
            for mode, fn in (
                ("vendor", project),
                ("triton", compiled),
                ("triton_repeat", compiled),
                ("vendor_repeat", project),
            ):
                warm = fn(x, w)
                torch.cuda.synchronize()
                del warm
                samples = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    out = fn(x, w)
                    torch.cuda.synchronize()
                    samples.append(time.monotonic() - started)
                record["modes"][mode] = dict(
                    seconds=samples,
                    median_seconds=statistics.median(samples),
                    effective_tflops=2
                    * b
                    * m
                    * n
                    * k
                    / statistics.median(samples)
                    / 1e12,
                )
            report["cases"].append(record)
            save()
            print(json.dumps(record), flush=True)
            del x, w, expected, actual, delta, out
    report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
