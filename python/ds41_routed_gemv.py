"""Experimental selected-expert decode FFN; no model/cache policy or lifetime ownership.

Registrations and completed-use events remain the caller/cache's responsibility.
Inputs/projection weights retain the existing BF16/FP8/packed storage contracts.
"""

import ctypes as C
import math
from pathlib import Path
import torch


class RoutedGemv:
    def __init__(self, backend, *, library=None):
        self.backend = backend
        self.library = C.CDLL(
            str(
                library
                or Path(__file__).resolve().parents[1]
                / "build/libds41_routed_gemv_probe.so"
            )
        )
        self.project = self.library.ds41_routed_gemv
        self.project.argtypes = [C.c_void_p] * 4 + [C.c_int] * 5 + [C.c_void_p]
        self.project.restype = C.c_int
        self.glu = self.library.ds41_routed_glu
        self.glu.argtypes = [C.c_void_p] * 7 + [C.c_int] * 4 + [C.c_float, C.c_void_p]
        self.glu.restype = C.c_int
        self.calls = 0

    def linear(self, projection, x, *, repeat=False, out=None):
        b = self.backend
        b.check((x, projection.pointers, projection.scale_pointers))
        experts = len(projection.weights)
        if x.dtype != torch.bfloat16 or x.shape != (
            (1 if repeat else experts),
            projection.k,
        ):
            raise ValueError("invalid selected GEMV input")
        if out is None and any(w is None for w in projection.weights):
            raise ValueError("partial projection requires admitted shared output")
        output = (
            out
            if out is not None
            else torch.empty(
                (experts, projection.n), dtype=torch.bfloat16, device=x.device
            )
        )
        b.check((output,))
        if output.dtype != torch.bfloat16 or output.shape != (experts, projection.n):
            raise ValueError("invalid GEMV output")
        b.ops._check(
            self.project(
                projection.pointers.data_ptr(),
                projection.scale_pointers.data_ptr(),
                x.data_ptr(),
                output.data_ptr(),
                projection.n,
                projection.k,
                experts,
                projection.bits,
                0 if repeat else projection.k,
                b.stream,
            )
        )
        self.calls += 1
        return output

    def ffn(self, groups, x, routing, *, limit=10.0, shared_fn=None):
        b = self.backend
        b.check((x, routing))
        if not groups or not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid GEMV FFN configuration")
        experts = len(groups[0][0].weights)
        dim, inter = groups[0][0].k, groups[0][0].n
        if (
            x.shape != (1, dim)
            or x.dtype != torch.bfloat16
            or routing.shape != (experts,)
            or routing.dtype != torch.float32
            or bool((~torch.isfinite(routing) | (routing < 0)).any())
        ):
            raise ValueError("invalid selected expert input/routing")
        coverage = [0] * experts
        for gate, up, down in groups:
            if (
                gate.n != inter
                or up.n != inter
                or gate.k != dim
                or up.k != dim
                or down.k != inter
                or down.n != dim
                or any(len(p.weights) != experts for p in (gate, up, down))
                or gate.bits != up.bits
            ):
                raise ValueError("incompatible selected FFN projections")
            mask = tuple(w is not None for w in gate.weights)
            if any(tuple(w is not None for w in p.weights) != mask for p in (up, down)):
                raise ValueError("inconsistent selected FFN membership")
            for e, active in enumerate(mask):
                coverage[e] += active
        if any(count != 1 for count in coverage):
            raise ValueError("selected groups must cover experts exactly once")
        activation = b.quantized_input(x)
        hidden = torch.empty((experts, inter), device=x.device, dtype=torch.bfloat16)
        for gate, up, down in groups:
            b.check(
                (gate.pointers, up.pointers, gate.scale_pointers, up.scale_pointers)
            )
            b.ops._check(
                self.glu(
                    gate.pointers.data_ptr(),
                    up.pointers.data_ptr(),
                    gate.scale_pointers.data_ptr(),
                    up.scale_pointers.data_ptr(),
                    activation.data_ptr(),
                    routing.data_ptr(),
                    hidden.data_ptr(),
                    inter,
                    dim,
                    experts,
                    gate.bits,
                    limit,
                    b.stream,
                )
            )
            self.calls += 1
        quantized = b.quantized_input(hidden)
        output = torch.empty((experts, dim), device=x.device, dtype=torch.bfloat16)
        for _, _, down in groups:
            self.linear(down, quantized, out=output)
        shared = torch.zeros_like(x) if shared_fn is None else shared_fn()
        b.check((shared,))
        if shared.shape != x.shape or shared.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("invalid shared expert output")
        return b.reduction(output, shared, experts)
