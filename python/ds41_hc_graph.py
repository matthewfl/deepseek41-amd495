"""Single-token graph replay of the original HC split/Sinkhorn operations.

No change to projection, F32 equations, reduction order or math implementation.
Private input buffers permit sharing one graph across blocks. Returned clones
keep earlier attention coefficients live across a later FFN graph replay.
"""

import math
import threading
import torch
from ds41_official_kernels import hc_split_sinkhorn


class GraphHCSplit:
    def __init__(self):
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.owner = threading.get_ident()
        self.graph = None
        self.configuration = None
        self.calls = self.fallbacks = self.captures = 0

    def __call__(self, mixes, scale, base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError("HC graph requires its owning thread/device/stream")
        width = (2 + hc_mult) * hc_mult
        values = (mixes, scale, base)
        if (
            hc_mult <= 0
            or sinkhorn_iters < 1
            or not math.isfinite(eps)
            or eps <= 0
            or mixes.ndim != 3
            or mixes.shape[-1] != width
            or scale.shape != (3,)
            or base.shape != (width,)
            or any(
                t.dtype != torch.float32
                or t.device.type != "cuda"
                or t.device.index != self.device
                or not t.is_contiguous()
                for t in values
            )
        ):
            raise ValueError(
                "contiguous same-device F32 HC operands/configuration required"
            )
        if mixes.shape[:2] != (1, 1):
            self.fallbacks += 1
            return hc_split_sinkhorn(mixes, scale, base, hc_mult, sinkhorn_iters, eps)
        configuration = (hc_mult, sinkhorn_iters, eps)
        if self.configuration is not None and configuration != self.configuration:
            raise ValueError("HC graph configuration cannot change after capture")
        if self.graph is None:
            inputs = tuple(torch.empty_like(t) for t in values)
            for target, value in zip(inputs, values):
                target.copy_(value)
            current = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    hc_split_sinkhorn(*inputs, hc_mult, sinkhorn_iters, eps)
            current.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                outputs = hc_split_sinkhorn(*inputs, hc_mult, sinkhorn_iters, eps)
            # Publish only after the whole graph captures successfully.
            self.inputs, self.outputs = inputs, outputs
            self.graph, self.configuration = graph, configuration
            self.captures += 1
        for target, value in zip(self.inputs, values):
            target.copy_(value)
        self.graph.replay()
        result = tuple(value.clone() for value in self.outputs)
        self.calls += 1
        return result

    def stats(self):
        return dict(
            mode="original_hc_split_graph",
            calls=self.calls,
            fallbacks=self.fallbacks,
            captures=self.captures,
            configuration=self.configuration,
            return_storage="independent_clones",
        )
