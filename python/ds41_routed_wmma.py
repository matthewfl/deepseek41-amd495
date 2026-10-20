"""Experimental packed routed projections and compiled FFN pointwise regions.

Projection registrations retain their tensors: keep them only for an admitted
expert batch, not in an unbudgeted permanent descriptor cache. The serving cache
must retain its immutable expert leases through queued GPU completion.
"""

from dataclasses import dataclass
import ctypes as C
import math
import operator
from pathlib import Path
import threading
from dataclasses import replace
import torch
import torch.nn.functional as F
from ds41_native import NativeOps


@dataclass
class Routes:
    experts: int
    tokens: int
    topk: int
    order: object
    bounds: object
    slots: object
    tiles: object
    count: object
    max_tiles: int
    bn: int
    active_mask: tuple | None = None


@dataclass(frozen=True)
class AdmittedWeight:
    """Validated immutable resident tensors; owned by their expert module.

    A proof is valid only while those tensors remain unchanged. It must never
    retain other experts or outlive the cache's immutable weight contract.
    """

    weight: object
    scale: object
    bits: int
    n: int
    k: int
    owner: object


@dataclass
class Projection:
    weights: tuple
    scales: tuple
    pointers: object
    scale_pointers: object
    bits: int
    n: int
    k: int


def swiglu(gate, up, routing, limit: float):
    gate, up = gate.float(), up.float()
    if limit > 0:
        gate = gate.clamp_max(limit)
        up = up.clamp(-limit, limit)
    return (F.silu(gate) * up * routing).to(torch.bfloat16)


def ordered_reduce(contributions, shared, topk: int):
    shaped = contributions.reshape(shared.shape[0], topk, shared.shape[1])
    result = torch.zeros_like(shared, dtype=torch.float32)
    for slot in range(topk):
        result = result + shaped[:, slot].float()
    return (result + shared.float()).to(torch.bfloat16)


class RoutedWmma:
    def __init__(
        self,
        *,
        ops=None,
        compiled_pointwise=True,
        library=None,
        route_tile=128,
        fp4_decode="scalar"
    ):
        if fp4_decode not in ("scalar", "pair"):
            raise ValueError("invalid FP4 decoder")
        self.fp4_decode = fp4_decode
        self.route_tile = operator.index(route_tile)
        if self.route_tile not in (16, 64, 128, 256):
            raise ValueError("route tile must be16,64,128or256")
        if self.route_tile == 16 and library is None:
            raise ValueError("16-row tile requires an explicit experimental library")
        self.ops = ops or NativeOps()
        self._admission_identity = object()
        self.device = torch.cuda.current_device()
        if (
            torch.cuda.get_device_properties(self.device).gcnArchName.split(":")[0]
            != "gfx1151"
        ):
            raise ValueError("routed WMMA requires gfx1151")
        self.owner = threading.get_ident()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.library = C.CDLL(
            str(
                library
                or Path(__file__).resolve().parents[1]
                / "build/libds41_routed_wmma_probe.so"
            )
        )
        self.decode = self.library.ds41_routed_decode_input
        self.decode.argtypes = [C.c_void_p] * 3 + [C.c_int, C.c_void_p]
        self.decode.restype = C.c_int
        self.builder = self.library.ds41_routed_build_tiles
        self.builder.argtypes = [C.c_void_p] * 2 + [C.c_int] * 2 + [C.c_void_p] * 3
        self.builder.restype = C.c_int
        self.project = getattr(
            self.library,
            (
                "ds41_routed_wmma_dynamic_pair"
                if fp4_decode == "pair"
                else "ds41_routed_wmma_dynamic"
            ),
        )
        self.project.argtypes = [C.c_void_p] * 8 + [C.c_int] * 6 + [C.c_void_p]
        self.project.restype = C.c_int
        self.activation = swiglu
        self.reduction = ordered_reduce
        if compiled_pointwise:
            options = {"triton.cudagraphs": False, "max_fusion_size": 4096}
            self.activation = torch.compile(
                swiglu, fullgraph=True, dynamic=True, options=options
            )
            self.reduction = torch.compile(
                ordered_reduce, fullgraph=True, dynamic=True, options=options
            )
        self.calls = self.route_preparations = self.input_decodes = 0

    def check(self, tensors=()):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("routed WMMA requires owning thread/device/stream")
        for tensor in tensors:
            if (
                tensor.device.type != "cuda"
                or tensor.device.index != self.device
                or not tensor.is_contiguous()
            ):
                raise ValueError("contiguous owning-device tensors required")
            tensor.record_stream(torch.cuda.current_stream())

    def register(self, weights, scales=None, *, bits):
        weights = tuple(weights)
        if not 1 <= len(weights) <= 1024 or bits not in (2, 4):
            raise ValueError("invalid expert projection set")
        scales = tuple(scales) if scales is not None else (None,) * len(weights)
        if len(scales) != len(weights):
            raise ValueError("scale count mismatch")
        first = next((w for w in weights if w is not None), None)
        if first is None:
            raise ValueError("empty projection registration")
        if (bits == 4 and first.ndim != 2) or (
            bits == 2 and (first.ndim != 3 or first.shape[-1] != 10)
        ):
            raise ValueError("invalid packed matrix shape")
        n, k = first.shape[0], first.shape[1] * (2 if bits == 4 else 32)
        if not n or n % 128 or not k or k % 64:
            raise ValueError("projection requires N%128=0 and K%64=0")
        self.check(tuple(w for w in weights if w is not None))
        for w, s in zip(weights, scales):
            if w is None:
                if s is not None:
                    raise ValueError("scale without weight")
                continue
            if w.shape != first.shape or w.dtype not in (
                torch.uint8,
                torch.int8,
                torch.float4_e2m1fn_x2,
            ):
                raise ValueError("invalid packed weight type/shape")
            if bits == 4:
                if (
                    w.data_ptr() % 16
                    or s is None
                    or s.shape != (n, k // 32)
                    or s.dtype not in (torch.uint8, torch.int8, torch.float8_e8m0fnu)
                ):
                    raise ValueError("invalid native FP4 scales/alignment")
                self.check((s,))
                byte = s.view(torch.uint8)
                if bool(((byte < 2) | (byte > 252)).any()):
                    raise ValueError(
                        "WMMA requires normal BF16-representable native weight scales"
                    )
            else:
                if w.dtype != torch.uint8 or s is not None or w.data_ptr() % 2:
                    raise ValueError("invalid FP2S matrix/alignment")
                if bool(((w[..., 8:] & 127) == 127).any()):
                    raise ValueError("invalid FP2S scale")
        pointers = torch.tensor(
            [w.data_ptr() if w is not None else 0 for w in weights],
            device="cuda",
            dtype=torch.int64,
        )
        scale_pointers = torch.tensor(
            [s.data_ptr() if s is not None else 0 for s in scales],
            device="cuda",
            dtype=torch.int64,
        )
        return Projection(weights, scales, pointers, scale_pointers, bits, n, k)

    def admit(self, weight, scale, *, bits):
        checked = self.register((weight,), (scale,), bits=bits)
        return AdmittedWeight(
            weight, scale, bits, checked.n, checked.k, self._admission_identity
        )

    def register_admitted(self, admissions):
        admissions = tuple(admissions)
        if not 1 <= len(admissions) <= 1024:
            raise ValueError("invalid admitted projection set")
        active = tuple(p for p in admissions if p is not None)
        if not active or any(
            not isinstance(p, AdmittedWeight) or p.owner is not self._admission_identity
            for p in active
        ):
            raise ValueError("foreign or empty weight admission")
        first = active[0]
        if any((p.bits, p.n, p.k) != (first.bits, first.n, first.k) for p in active):
            raise ValueError("inconsistent admitted projection shape/precision")
        weights = tuple(p.weight if p is not None else None for p in admissions)
        scales = tuple(p.scale if p is not None else None for p in admissions)
        self.check(tuple(w for w in weights + scales if w is not None))
        pointers = torch.tensor(
            [w.data_ptr() if w is not None else 0 for w in weights],
            device="cuda",
            dtype=torch.int64,
        )
        scale_pointers = torch.tensor(
            [s.data_ptr() if s is not None else 0 for s in scales],
            device="cuda",
            dtype=torch.int64,
        )
        return Projection(
            weights, scales, pointers, scale_pointers, first.bits, first.n, first.k
        )

    def prepare(self, indices, experts, *, bn=None):
        self.check((indices,))
        experts, bn = operator.index(experts), (
            self.route_tile if bn is None else operator.index(bn)
        )
        if (
            indices.ndim != 2
            or indices.dtype not in (torch.int32, torch.int64)
            or not 1 <= experts <= 1024
            or bn not in (16, 64, 128, 256)
        ):
            raise ValueError("invalid route geometry")
        tokens, topk = indices.shape
        routes = tokens * topk
        if not tokens or not 1 <= topk <= experts or routes >= 2**31:
            raise ValueError("invalid route size")
        if bool(((indices < 0) | (indices >= experts)).any()):
            raise ValueError("expert index outside projection set")
        sorted_ids, slots = indices.sort(dim=-1)
        if topk > 1 and bool((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()):
            raise ValueError("duplicate expert choice")
        flat = sorted_ids.flatten()
        order = flat.argsort(stable=True).to(torch.int32)
        counts = torch.bincount(flat.to(torch.int64), minlength=experts)
        bounds = torch.cat(
            [torch.zeros(1, device="cuda", dtype=torch.int64), counts.cumsum(0)]
        ).to(torch.int32)
        max_tiles = routes // bn + min(experts, routes)
        if max_tiles > 65535:
            raise ValueError("route tile grid exceeds kernel bound")
        tiles = torch.empty((max_tiles, 2), device="cuda", dtype=torch.int32)
        count = torch.empty((), device="cuda", dtype=torch.int32)
        self.ops._check(
            self.builder(
                bounds.data_ptr(),
                None,
                experts,
                bn,
                tiles.data_ptr(),
                count.data_ptr(),
                self.stream,
            )
        )
        self.route_preparations += 1
        return Routes(
            experts, tokens, topk, order, bounds, slots, tiles, count, max_tiles, bn
        )

    def quantized_input(self, x, *, fallback_on_overflow=False):
        self.check((x,))
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 64:
            raise ValueError("BF16 matrix with K%64=0 required")
        q, s = self.ops.quantize(x)
        if bool((s > 246).any()):
            if fallback_on_overflow:
                return None
            raise ValueError("activation exceeds BF16 compute representability")
        out = torch.empty_like(x)
        self.ops._check(
            self.decode(
                q.data_ptr(), s.data_ptr(), out.data_ptr(), q.numel(), self.stream
            )
        )
        self.input_decodes += 1
        return out

    def linear(self, projection, x, routes, *, divisor, out=None):
        self.check(
            (
                x,
                projection.pointers,
                projection.scale_pointers,
                routes.order,
                routes.bounds,
                routes.tiles,
                routes.count,
            )
        )
        divisor = operator.index(divisor)
        total = routes.tokens * routes.topk
        if (
            projection.pointers.numel() != routes.experts
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != projection.k
            or divisor not in (1, routes.topk)
            or x.shape[0] * divisor != total
        ):
            raise ValueError("routed projection operands mismatch")
        mask = tuple(w is not None for w in projection.weights)
        if not all(mask) and routes.active_mask != mask:
            raise ValueError("partial projections require matching masked route plan")
        output = (
            out
            if out is not None
            else torch.empty(
                (total, projection.n), device=x.device, dtype=torch.bfloat16
            )
        )
        self.check((output,))
        if output.shape != (total, projection.n) or output.dtype != torch.bfloat16:
            raise ValueError("invalid projection output")
        self.ops._check(
            self.project(
                projection.pointers.data_ptr(),
                projection.scale_pointers.data_ptr(),
                x.data_ptr(),
                routes.tiles.data_ptr(),
                routes.bounds.data_ptr(),
                routes.order.data_ptr(),
                output.data_ptr(),
                routes.count.data_ptr(),
                projection.n,
                projection.k,
                routes.max_tiles,
                divisor,
                projection.bits,
                routes.bn,
                self.stream,
            )
        )
        self.calls += 1
        return output

    def masked_routes(self, routes, projection):
        mask = tuple(w is not None for w in projection.weights)
        active = projection.pointers.ne(0)
        size = int((routes.bounds[1:] - routes.bounds[:-1])[active].sum().item())
        if not size:
            return None
        maximum = size // routes.bn + min(sum(mask), size)
        tiles = torch.empty((maximum, 2), device="cuda", dtype=torch.int32)
        count = torch.empty((), device="cuda", dtype=torch.int32)
        self.ops._check(
            self.builder(
                routes.bounds.data_ptr(),
                projection.pointers.data_ptr(),
                routes.experts,
                routes.bn,
                tiles.data_ptr(),
                count.data_ptr(),
                self.stream,
            )
        )
        return replace(
            routes, tiles=tiles, count=count, max_tiles=maximum, active_mask=mask
        )

    def ffn(self, gate, up, down, x, indices, routing, **kwargs):
        return self.ffn_groups(((gate, up, down),), x, indices, routing, **kwargs)

    def ffn_stream(
        self,
        groups,
        x,
        indices,
        routing,
        *,
        experts,
        limit=10.0,
        shared=None,
        shared_fn=None
    ):
        """Consume admitted expert groups lazily, submitting gate/up as they arrive.

        The caller owns immutable leases through all submitted work, including
        exceptions while advancing the iterator. Down projections start only
        after complete selected-route coverage is verified. This API does not
        allocate a weight cache or perform IO; the caller bounds each group.
        """
        self.check((x, indices, routing))
        experts = operator.index(experts)
        if (
            not math.isfinite(limit)
            or limit < 0
            or routing.shape != indices.shape
            or routing.dtype != torch.float32
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[0] != indices.shape[0]
        ):
            raise ValueError("invalid streamed FFN operands")
        if shared is not None and shared_fn is not None:
            raise ValueError("choose shared tensor or callback")
        if bool((~torch.isfinite(routing) | (routing < 0)).any()):
            raise ValueError("invalid routing values")
        routes = self.prepare(indices, experts)
        weights = routing.gather(1, routes.slots).reshape(-1, 1)
        activation = self.quantized_input(x)
        total = routes.tokens * routes.topk
        g = u = None
        inter = None
        plans = []
        coverage = [0] * experts
        for gate, up, down in groups:
            if inter is None:
                inter = gate.n
            if (
                gate.n != inter
                or up.n != inter
                or gate.k != x.shape[1]
                or up.k != x.shape[1]
                or down.k != inter
                or down.n != x.shape[1]
                or any(len(p.weights) != experts for p in (gate, up, down))
            ):
                raise ValueError("incompatible streamed FFN matrices")
            mask = tuple(w is not None for w in gate.weights)
            if not any(mask):
                raise ValueError("empty streamed projection membership")
            if any(tuple(w is not None for w in p.weights) != mask for p in (up, down)):
                raise ValueError("inconsistent streamed projection membership")
            if any(active and coverage[e] for e, active in enumerate(mask)):
                raise ValueError("streamed FFN expert covered more than once")
            for e, active in enumerate(mask):
                coverage[e] += active
            if g is None:
                g = torch.empty((total, inter), device=x.device, dtype=torch.bfloat16)
                u = torch.empty_like(g)
            plan = self.masked_routes(routes, gate)
            if plan is None:
                continue
            self.linear(gate, activation, plan, divisor=routes.topk, out=g)
            self.linear(up, activation, plan, divisor=routes.topk, out=u)
            plans.append((down, plan))
        valid = torch.tensor(coverage, device=x.device, dtype=torch.int32)
        if not plans or bool((valid[indices] != 1).any()):
            raise ValueError("streamed FFN groups must cover every selected expert")
        hidden = self.activation(g, u, weights, float(limit))
        del g, u, activation
        quantized = self.quantized_input(hidden)
        del hidden
        output = torch.empty((total, x.shape[1]), device=x.device, dtype=torch.bfloat16)
        for down, plan in plans:
            self.linear(down, quantized, plan, divisor=1, out=output)
        del quantized
        if shared_fn is not None:
            shared = shared_fn()
        if shared is None:
            shared = torch.zeros_like(x)
        self.check((shared,))
        if shared.shape != x.shape or shared.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("invalid shared expert output")
        return self.reduction(output, shared, routes.topk)

    def ffn_groups(
        self, groups, x, indices, routing, *, limit=10.0, shared=None, shared_fn=None
    ):
        self.check((x, indices, routing))
        if (
            not groups
            or not math.isfinite(limit)
            or limit < 0
            or routing.shape != indices.shape
            or routing.dtype != torch.float32
        ):
            raise ValueError("invalid FFN routing/clamp")
        if bool((~torch.isfinite(routing) | (routing < 0)).any()):
            raise ValueError("invalid routing values")
        experts = len(groups[0][0].weights)
        coverage = [0] * experts
        dim, inter = groups[0][0].k, groups[0][0].n
        for gate, up, down in groups:
            if (
                gate.n != inter
                or up.n != inter
                or gate.k != dim
                or up.k != dim
                or down.k != inter
                or down.n != dim
                or any(len(p.weights) != experts for p in (gate, up, down))
            ):
                raise ValueError("incompatible FFN matrices")
            mask = tuple(w is not None for w in gate.weights)
            if any(tuple(w is not None for w in p.weights) != mask for p in (up, down)):
                raise ValueError("inconsistent projection membership")
            for e, active in enumerate(mask):
                coverage[e] += active
        routes = self.prepare(indices, experts)
        valid = torch.tensor(coverage, device="cuda", dtype=torch.int32)
        if bool((valid[indices] != 1).any()):
            raise ValueError("FFN groups must cover every selected expert exactly once")
        weights = routing.gather(1, routes.slots).reshape(-1, 1)
        activation = self.quantized_input(x)
        total = routes.tokens * routes.topk
        g = torch.empty((total, inter), device="cuda", dtype=torch.bfloat16)
        u = torch.empty_like(g)
        plans = []
        for gate, up, down in groups:
            if len(groups) == 1:
                plan = replace(
                    routes, active_mask=tuple(w is not None for w in gate.weights)
                )
            else:
                plan = self.masked_routes(routes, gate)
            if plan is None:
                continue
            self.linear(gate, activation, plan, divisor=routes.topk, out=g)
            self.linear(up, activation, plan, divisor=routes.topk, out=u)
            plans.append((down, plan))
        hidden = self.activation(g, u, weights, float(limit))
        # These inference intermediates have no later consumers. All operators
        # use the owning stream, so allocator reuse remains ordered after use.
        del g, u, activation
        quantized = self.quantized_input(hidden)
        del hidden
        output = torch.empty((total, dim), device="cuda", dtype=torch.bfloat16)
        for down, plan in plans:
            self.linear(down, quantized, plan, divisor=1, out=output)
        del quantized
        if shared_fn is not None:
            if shared is not None:
                raise ValueError("choose shared tensor or callback")
            shared = shared_fn()
        if shared is None:
            shared = torch.zeros_like(x)
        self.check((shared,))
        if shared.shape != x.shape or shared.dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("invalid shared expert output")
        return self.reduction(output, shared, routes.topk)
