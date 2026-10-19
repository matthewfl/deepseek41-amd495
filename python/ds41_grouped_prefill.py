"""Bounded grouped-output prefill using the existing native QAT and vendor BMM.

Borrows the runtime's DenseVendorCache: no second persistent weight cache.
Original FP8 weights/scales remain authoritative. BMM accumulation order may
change; component equivalence/error is separate from model qualification.
"""

import math
import torch
from ds41_routed_wmma import RoutedWmma
from ds41_vendor import vendor_math


class GroupedPrefill:
    def __init__(self, cache, *, ops, batch_major=False):
        if cache.grouped:
            raise ValueError("grouped prefill BMM requires full-GEMM dense cache")
        if type(batch_major) is not bool:
            raise ValueError("batch-major selection must be boolean")
        self.batch_major = batch_major
        self.weights = cache
        self.quantizer = RoutedWmma(ops=ops, compiled_pointwise=False)
        self.calls = self.fallbacks = self.chunks = 0
        self.peak_workspace = 0
        self.active = True

    @torch.inference_mode()
    def __call__(self, projection, x):
        cache = self.weights
        cache._check()
        dense = projection.dense
        groups, n, k = (
            projection.groups,
            projection.rows_per_group,
            dense.weight.shape[1],
        )
        if (
            x.ndim < 2
            or x.dtype != torch.bfloat16
            or x.device != dense.weight.device
            or x.shape[-2:] != (groups, k)
            or dense.bits != 8
        ):
            raise ValueError(
                "grouped prefill requires matching BF16 input and FP8 weights"
            )
        rows = math.prod(x.shape[:-2])
        if not (
            self.active
            and cache.active
            and cache.allow_admission
            and cache.budget
            and rows >= 32
        ):
            self.fallbacks += 1
            return None
        try:
            flat = x.view(rows, groups, k)
        except RuntimeError:
            self.fallbacks += 1
            return None
        # Native FP8 QAT + BF16 decode, optional bounded contiguous input copy,
        # and BMM block output. The returned full output is separately admitted.
        row_bytes = groups * (k * (3 + 1 / 16) + 2 * n)
        if self.batch_major:
            row_bytes += groups * k * 2
        if not flat.is_contiguous():
            row_bytes += groups * k * 2
        row_bytes = math.ceil(row_bytes)
        affordable = min(cache.chunk_rows, cache.workspace // row_bytes, 8192, rows)
        if affordable < 1:
            self.fallbacks += 1
            return None
        chunk = 1 << (affordable.bit_length() - 1)
        output_bytes = rows * groups * n * 2
        charge = chunk * row_bytes
        free, _ = torch.cuda.mem_get_info(cache.device)
        unused = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        if free + unused < output_bytes + charge + cache.reserve:
            self.fallbacks += 1
            return None
        weight = cache._weight(dense)
        if weight is None:
            self.fallbacks += 1
            return None
        weight = weight.reshape(groups, n, k)
        output = torch.empty((rows, groups, n), device=x.device, dtype=x.dtype)
        for first in range(0, rows, chunk):
            last = min(rows, first + chunk)
            value = flat[first:last].contiguous().view((last - first) * groups, k)
            activation = self.quantizer.quantized_input(
                value, fallback_on_overflow=True
            )
            if activation is None:
                self.fallbacks += 1
                return None
            activation = activation.reshape(last - first, groups, k)
            left = activation.transpose(0, 1)
            if self.batch_major:
                left = left.contiguous()
            with vendor_math():
                block = torch.bmm(left, weight.transpose(1, 2)).transpose(0, 1)
            output[first:last].copy_(block)
            self.chunks += 1
            del value, activation, left, block
        self.calls += 1
        self.peak_workspace = max(self.peak_workspace, charge)
        return output.reshape(*x.shape[:-1], n)

    def stats(self):
        return dict(
            calls=self.calls,
            fallbacks=self.fallbacks,
            chunks=self.chunks,
            peak_workspace_bytes=self.peak_workspace,
            workspace_budget_bytes=self.weights.workspace,
            batch_major=self.batch_major,
            persistent_weight_owner="shared_dense_vendor_cache",
            activation="native_fp8_qat_bf16_decode",
            active=self.active,
        )
