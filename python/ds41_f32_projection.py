"""Bounded fixed-geometry vendor F32 projection for inference control paths.

Source weights remain BF16/F32. BF16-to-F32 expansion is lossless and transient.
There is no permanent derived-weight cache and no arithmetic-changing fallback.
Callers admit returned output storage separately from this operator's scratch.
The explicit bf16_triton mode accepts only already-BF16 operands and returns F32.
"""

import hashlib
import ast
import json
from collections import Counter
import math
import operator
from pathlib import Path
import threading
import torch
import torch.nn.functional as F
from ds41_vendor import vendor_math


def bf16_f32_bmm(x, weight):
    return torch.bmm(x[None], weight.T[None], out_dtype=torch.float32)[0]


class FixedF32Projection:
    def __init__(self, *, rows=128, workspace=64 << 20, reserve=256 << 20, mode="f32"):
        self.rows = operator.index(rows)
        self.workspace = operator.index(workspace)
        self.reserve = operator.index(reserve)
        if (
            self.rows not in (32, 64, 128, 256)
            or not 0 <= self.workspace <= 512 << 20
            or self.reserve < 0
            or mode not in ("f32", "bf16_triton")
        ):
            raise ValueError("invalid fixed F32 projection limits")
        self.owner = threading.get_ident()
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.blas = str(torch.backends.cuda.preferred_blas_library())
        self.mode = mode
        self.input_dtype = torch.float32 if mode == "f32" else torch.bfloat16
        self.project = (
            F.linear
            if mode == "f32"
            else torch.compile(
                bf16_f32_bmm,
                fullgraph=True,
                dynamic=False,
                options={
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "autotune_fallback_to_aten": False,
                    "triton.cudagraphs": False,
                },
            )
        )
        self.calls = self.chunks = self.peak_workspace = self.peak_output = 0
        self._prepared = None
        self.identity = dict(
            mode="fixed_vendor_f32" if mode == "f32" else "fixed_triton_bf16_f32",
            input_dtype=str(self.input_dtype),
            output_dtype=str(torch.float32),
            rows=self.rows,
            workspace_bytes=self.workspace,
            preferred_blas=self.blas,
            torch_version=torch.__version__,
            hip_version=torch.version.hip,
            implementation_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        )

    @staticmethod
    def _geometry(weight):
        return (
            tuple(weight.shape),
            str(weight.dtype),
            type(weight).__qualname__,
            bool(weight.requires_grad),
            bool(weight.is_inference()),
        )

    def _compiled_manifest(self, n, k):
        """Identify the selected static wrapper, excluding autotune candidates.

        Kernel source/launch hashes exclude cache paths and AOT ordinal comments.
        Ambiguous or absent provenance fails before runtime adapters are bound.
        """
        from torch._inductor.codecache import PyCodeCache

        choices = {}
        for module in PyCodeCache.modules:
            source = Path(module.__file__).read_text()
            if "aten.bmm.dtype" not in source or "*bf16" not in source:
                continue
            tree = ast.parse(source)
            shapes = Counter()
            kernels = {}
            launches = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "assert_size_stride"
                ):
                    try:
                        shapes[tuple(ast.literal_eval(node.args[1]))] += 1
                    except (ValueError, TypeError):
                        pass
                if isinstance(node.func, ast.Attribute) and node.func.attr == "triton":
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[1], ast.Constant)
                    ):
                        name, code = node.args[0].value, node.args[1].value
                        if isinstance(code, str) and "*fp32" in code:
                            kernels[name] = hashlib.sha256(code.encode()).hexdigest()
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run"
                    and isinstance(node.func.value, ast.Name)
                ):
                    launches.append((node.func.value.id, ast.unparse(node)))
            required = Counter([(self.rows, k), (n, k)])
            if any(shapes[shape] < count for shape, count in required.items()):
                continue
            selected = [(name, call) for name, call in launches if name in kernels]
            if not selected:
                continue
            manifest = dict(
                shape=[self.rows, n, k],
                kernels=[dict(name=name, sha256=kernels[name]) for name, _ in selected],
                launches=[call for _, call in selected],
            )
            digest = hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode()
            ).hexdigest()
            choices[digest] = manifest
        if len(choices) != 1:
            raise RuntimeError(
                f"expected one compiled projection choice for{n}x{k}; found{len(choices)}"
            )
        digest, manifest = next(iter(choices.items()))
        return dict(sha256=digest, **manifest)

    @torch.inference_mode()
    def prepare(self, weights):
        """Warm actual parameter geometries once, then prohibit new variants."""
        if self._prepared is not None:
            raise RuntimeError("fixed projection is already prepared")
        prepared = set()
        manifests = {}
        for weight in weights:
            key = self._geometry(weight)
            if key in prepared:
                continue
            n, k = weight.shape
            sample = torch.zeros(1, k, device=weight.device, dtype=self.input_dtype)
            result = self.linear(sample, weight)
            torch.cuda.synchronize(self.device)
            del result, sample
            if self.mode == "bf16_triton":
                manifests[(n, k)] = self._compiled_manifest(n, k)
            prepared.add(key)
        if not prepared:
            raise ValueError("no router weights to prepare")
        self.identity["prepared_weights"] = sorted(prepared)
        self.identity["compiled_geometries"] = [
            manifests[key] for key in sorted(manifests)
        ]
        self._prepared = frozenset(prepared)

    @torch.inference_mode()
    def linear(self, x, weight):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError(
                "fixed F32 projection requires owning thread/device/stream"
            )
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
            or str(torch.backends.cuda.preferred_blas_library()) != self.blas
        ):
            raise RuntimeError("fixed F32 projection precision/backend changed")
        if (
            x.dtype != self.input_dtype
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or (self.mode == "bf16_triton" and weight.dtype != torch.bfloat16)
            or x.ndim < 2
            or weight.ndim != 2
            or x.shape[-1] != weight.shape[1]
            or x.device.type != "cuda"
            or x.device.index != self.device
            or weight.device != x.device
            or not x.is_contiguous()
            or not weight.is_contiguous()
        ):
            raise ValueError(
                "contiguous operands matching the selected projection precision required"
            )
        if self._prepared is not None and self._geometry(weight) not in self._prepared:
            raise RuntimeError("unprepared fixed projection parameter geometry")
        count = math.prod(x.shape[:-1])
        n, k = weight.shape
        if not 1 <= count <= 1 << 20 or not n or not k:
            raise ValueError("invalid fixed F32 projection geometry")
        conversion = (
            n * k * 4 if self.mode == "f32" and weight.dtype == torch.bfloat16 else 0
        )
        # Allocator blocks can exceed requested tensor sizes. Include an
        # explicit allowance instead of treating payload bytes as peak memory.
        input_bytes = 4 if self.mode == "f32" else 2
        charge = conversion + self.rows * (k * input_bytes + n * 4) + (4 << 20)
        if charge > self.workspace:
            raise MemoryError("fixed F32 projection exceeds admitted scratch")
        output_bytes = count * n * 4
        free, _ = torch.cuda.mem_get_info(self.device)
        unused = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        if free + unused < charge + output_bytes + self.reserve:
            raise MemoryError("fixed F32 projection lacks output/scratch headroom")
        stream = torch.cuda.current_stream()
        x.record_stream(stream)
        weight.record_stream(stream)
        derived = weight.float() if self.mode == "f32" else weight
        flat = x.reshape(count, k)
        output = torch.empty(count, n, device=x.device, dtype=torch.float32)
        with vendor_math():
            for first in range(0, count, self.rows):
                live = min(self.rows, count - first)
                padded = torch.zeros(
                    self.rows, k, device=x.device, dtype=self.input_dtype
                )
                padded[:live].copy_(flat[first : first + live])
                projected = self.project(padded, derived)
                output[first : first + live].copy_(projected[:live])
                del projected, padded
                self.chunks += 1
        self.calls += 1
        self.peak_workspace = max(self.peak_workspace, charge)
        self.peak_output = max(self.peak_output, output_bytes)
        return output.reshape(*x.shape[:-1], n)

    def stats(self):
        return dict(
            **self.identity,
            calls=self.calls,
            chunks=self.chunks,
            peak_workspace_bytes=self.peak_workspace,
            peak_output_bytes=self.peak_output,
            derived_weight_cache_bytes=0,
            memory_scope="warmed scratch includes any transient F32 weight, fixed input pad, GEMM output and4MiB allocator allowance; returned output separate; compiler/autotune and vendor/driver workspace excluded; unusual allocator policies need separate qualification",
        )
