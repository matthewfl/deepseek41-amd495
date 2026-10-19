"""Optional bounded derived BF16 cache for original FP8 dense matrices.

Canonical FP8/E8M0 weights stay in their owning modules. Expansion is checked
for exact representability; vendor accumulation may differ from the reference.
Only the owning runtime thread/stream may use this cache. Torch owns derived
storage and retains queued uses through its stream-aware allocator.
"""

from collections import OrderedDict
from contextlib import contextmanager
import math
import operator
import threading
import weakref
import torch
import torch.nn.functional as F


@contextmanager
def vendor_math():
    """Select full accumulation and deterministic BLAS for owned execution.

    Runtime GPU submission is serialized. Restore process-wide Torch settings
    before returning so unrelated regions keep their configured behavior.
    """
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def vendor_linear(x, weight):
    if (
        torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    ):
        return F.linear(x, weight)
    with vendor_math():
        return F.linear(x, weight)


class DenseVendorCache:
    def __init__(
        self,
        budget,
        *,
        reserve=2 << 30,
        chunk_rows=128,
        active=True,
        grouped=False,
        workspace_bytes=128 << 20
    ):
        self.budget = operator.index(budget)
        self.reserve = operator.index(reserve)
        self.chunk_rows = operator.index(chunk_rows)
        if type(grouped) is not bool:
            raise ValueError("grouped projection must be boolean")
        self.grouped = grouped
        self.workspace = operator.index(workspace_bytes)
        if self.workspace < 0 or (grouped and not self.workspace):
            raise ValueError("grouped projection requires workspace")
        self.peak_workspace = 0
        self.calls = self.chunks = 0
        if (
            self.budget < 0
            or self.reserve < 0
            or not 1 <= self.chunk_rows <= (128 if grouped else 8192)
        ):
            raise ValueError("invalid vendor cache budget/workspace")
        self.owner = threading.get_ident()
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.entries = OrderedDict()
        self.rejected = weakref.WeakKeyDictionary()
        self.resident = self.hits = self.builds = self.evictions = self.fallbacks = 0
        self.allow_admission = True
        self.active = bool(active)

    @contextmanager
    def scope(self, enabled):
        self._check()
        previous = self.active
        self.active = bool(enabled)
        try:
            yield
        finally:
            self.active = previous

    def _check(self):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream().cuda_stream != self.stream
        ):
            raise RuntimeError(
                "vendor dense cache requires its owning thread/device/stream"
            )

    def _evict(self):
        _, value = self.entries.popitem(last=False)
        self.resident -= value.numel() * 2
        self.evictions += 1

    def set_budget(self, budget, *, reclaim=False):
        self._check()
        budget = operator.index(budget)
        if budget < 0:
            raise ValueError("negative vendor cache budget")
        self.budget = budget
        while self.resident > budget:
            self._evict()
        if reclaim:
            torch.cuda.empty_cache()

    def set_admission(self, enabled, *, reclaim=False):
        self._check()
        self.allow_admission = bool(enabled)
        if not enabled:
            while self.entries:
                self._evict()
        if reclaim:
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _weight(self, dense):
        if dense in self.entries:
            self.hits += 1
            self.entries.move_to_end(dense)
            return self.entries[dense]
        if not self.allow_admission or dense in self.rejected:
            return None
        w, scales = dense.weight, dense.scale.view(torch.uint8)
        n, k = w.shape
        size = n * k * 2
        if size > self.budget:
            return None
        while self.resident + size > self.budget:
            self._evict()
        free, _ = torch.cuda.mem_get_info(self.device)
        # Include bounded conversion/output scratch, beyond permanent cache.
        if free < size + self.reserve + max(
            32 << 20, self.workspace if self.grouped else 0
        ):
            return None
        if w.numel() > 2**31 - 1:
            self.rejected[dense] = "matrix exceeds native conversion indexing"
            return None
        try:
            expanded = dense.ops.expand_fp8_bf16(w, scales)
        except torch.OutOfMemoryError:
            return None
        if expanded is None:
            self.rejected[dense] = "not exactly representable as finite BF16"
            return None
        self.entries[dense] = expanded
        self.resident += size
        self.builds += 1
        return expanded

    @torch.inference_mode()
    def linear(self, dense, x, *, start=0, end=None):
        self._check()
        n, k = dense.weight.shape
        end = n if end is None else end
        if (
            dense.bits != 8
            or x.dtype != torch.bfloat16
            or x.shape[-1] != k
            or not 0 <= start < end <= n
        ):
            raise ValueError("invalid native FP8 vendor projection")
        rows = math.prod(x.shape[:-1])
        if (
            not rows
            or x.device != dense.weight.device
            or x.device.type != "cuda"
            or x.device.index != self.device
        ):
            raise ValueError("nonempty same-device vendor operands required")
        if (
            not self.budget
            or not self.active
            or not self.allow_admission
            or (self.grouped and rows < 32)
            or (rows == 1 and (end - start) * k < (16 << 20))
        ):
            self.fallbacks += 1
            return None
        working_rows = self.chunk_rows
        charge = 0
        if not self.grouped:
            # Bound expanded activation/conversion and per-chunk GEMM output
            # scratch separately from the returned full output and weight LRU.
            per_row = 20 * k + 32 * (k // 32) + 2 * (end - start)
            working_rows = min(working_rows, self.workspace // per_row)
            if working_rows < 1:
                self.fallbacks += 1
                return None
            charge = working_rows * per_row
        if self.grouped:
            # reshape may materialize the entire noncontiguous input, beyond
            # the per-chunk quantizer temporaries. Charge it conservatively.
            output_bytes = rows * (end - start) * 2
            if not x.is_contiguous():
                output_bytes += rows * k * 2
            row_bytes = (end - start) * ((k // 32) * 4 + 2) + k * 16
            working_rows = min(
                32, self.chunk_rows, (self.workspace - output_bytes) // row_bytes
            )
            if working_rows < 1:
                self.fallbacks += 1
                return None
            charge = output_bytes + working_rows * row_bytes
        weight = self._weight(dense)
        if weight is None:
            self.fallbacks += 1
            return None
        if charge:
            free, _ = torch.cuda.mem_get_info(self.device)
            unused = max(
                0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            )
            if free + unused < charge + self.reserve:
                self.fallbacks += 1
                return None
            self.peak_workspace = max(self.peak_workspace, charge)
        try:
            flat = x.view(rows, k)
        except RuntimeError:
            # A reshape copy of the full input is outside chunk scratch.
            self.fallbacks += 1
            return None
        result = torch.empty((rows, end - start), device=x.device, dtype=torch.bfloat16)
        for begin in range(0, rows, working_rows):
            stop = min(begin + working_rows, rows)
            values, scales = dense.ops.quantize(flat[begin:stop].contiguous())
            # The native quantizer's minimum scale guarantees no BF16
            # underflow. Above this upper bound, use the canonical operator.
            if bool((scales > 246).any()):
                self.fallbacks += 1
                return None
            factor = torch.ldexp(
                torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
            )
            activation = (
                (
                    values.float().reshape(stop - begin, k // 32, 32)
                    * factor.unsqueeze(-1)
                )
                .flatten(1)
                .to(torch.bfloat16)
            )
            if self.grouped:
                with vendor_math():
                    partials = torch.bmm(
                        activation.reshape(stop - begin, k // 32, 32).transpose(0, 1),
                        weight[start:end]
                        .reshape(end - start, k // 32, 32)
                        .permute(1, 2, 0),
                        out_dtype=torch.float32,
                    )
                    result[begin:stop].copy_(dense.ops.ordered_groups(partials))
                del partials
            else:
                result[begin:stop].copy_(vendor_linear(activation, weight[start:end]))
            self.chunks += 1
            del activation, values, scales, factor
        self.calls += 1
        return result.reshape(*x.shape[:-1], end - start)

    def stats(self):
        return dict(
            budget_bytes=self.budget,
            resident_payload_bytes=self.resident,
            entries=len(self.entries),
            hits=self.hits,
            builds=self.builds,
            evictions=self.evictions,
            fallbacks=self.fallbacks,
            rejected_weights=len(self.rejected),
            allow_admission=self.allow_admission,
            active=self.active,
            calls=self.calls,
            chunks=self.chunks,
            grouped=self.grouped,
            workspace_budget_bytes=self.workspace,
            peak_workspace_bytes=self.peak_workspace,
            conversion="native_fp8_bf16",
            conversion_workspace_bytes=4,
            activation_chunk_rows=(
                min(32, self.chunk_rows) if self.grouped else self.chunk_rows
            ),
        )

    def close(self):
        self.set_budget(0, reclaim=True)
        self.rejected.clear()


class TransientFp4Projection:
    """Opt-in derived compute workspace; owns no source or expanded weights.

    Budget covers this call's output and conservative conversion temporaries.
    Caller retains responsibility for existing input/FFN tensors and admission.
    Stream-aware Torch allocation handles queued derived-weight GEMM uses.
    """

    def __init__(
        self, budget, *, min_rows=5, reserve=2 << 30, grouped=False, chunk_rows=32
    ):
        self.budget = operator.index(budget)
        if type(grouped) is not bool:
            raise ValueError("grouped selection must be boolean")
        self.grouped = grouped
        self.chunk_rows = operator.index(chunk_rows)
        if not 1 <= self.chunk_rows <= 128:
            raise ValueError("invalid transient row chunk")
        self.chunks = 0
        self.min_rows = operator.index(min_rows)
        self.reserve = operator.index(reserve)
        if self.budget < 0 or self.min_rows < 2 or self.reserve < 0:
            raise ValueError("invalid transient projection limits")
        self.owner = threading.get_ident()
        self.device = torch.cuda.current_device()
        self.stream = torch.cuda.current_stream(self.device).cuda_stream
        self.calls = self.fallbacks = self.peak_workspace_bytes = 0
        self.peak_output_bytes = 0
        self.active = True
        self.allow_admission = True

    def linear(self, dense, x):
        if (
            threading.get_ident() != self.owner
            or torch.cuda.current_device() != self.device
            or torch.cuda.current_stream(self.device).cuda_stream != self.stream
        ):
            raise RuntimeError(
                "transient projection requires owning thread/device/stream"
            )
        if dense.bits != 4 or x.dtype != torch.bfloat16 or x.ndim < 1:
            raise ValueError("native FP4 projection and BF16 inputs required")
        n, packed_k = dense.weight.shape
        k = packed_k * 2
        if not n or not k or k % 32:
            raise ValueError("invalid transient FP4 matrix geometry")
        if x.shape[-1] != k or x.device != dense.weight.device:
            raise ValueError("invalid transient FP4 projection operands")
        rows = math.prod(x.shape[:-1])
        if self.grouped:
            fixed_charge = 6 * n * k + 4 + 2 * rows * n
            if not x.is_contiguous():
                fixed_charge += 2 * rows * k
            per_row = 20 * k + 32 * (k // 32) + 4 * (k // 32) * n + 2 * n
            affordable = max(0, (self.budget - fixed_charge) // per_row)
            working_rows = min(rows, self.chunk_rows, affordable)
            charge = fixed_charge + working_rows * per_row
        else:
            # Large/hot experts must remain GEMMs instead of dropping to one
            # GEMV per routed row when the whole activation exceeds scratch.
            # The returned projection is caller-owned output, not scratch.
            fixed_charge = n * k * 2 + 4
            per_row = 20 * k + 32 * (k // 32) + 2 * n
            affordable = max(0, (self.budget - fixed_charge) // per_row)
            working_rows = min(rows, 2048, affordable)
            charge = fixed_charge + working_rows * per_row
        if (
            not self.active
            or working_rows < 1
            or rows < self.min_rows
            or charge > self.budget
            or not self.allow_admission
            or dense.ops.linear_kernel == "mxfp4_q8"
        ):
            self.fallbacks += 1
            return None
        free, _ = torch.cuda.mem_get_info(self.device)
        unused = max(
            0,
            torch.cuda.memory_reserved(self.device)
            - torch.cuda.memory_allocated(self.device),
        )
        output_charge = 0 if self.grouped else 2 * rows * n
        if free + unused < charge + output_charge + self.reserve:
            self.fallbacks += 1
            return None
        self.peak_workspace_bytes = max(self.peak_workspace_bytes, charge)
        weight = dense.ops.expand_fp4_bf16(
            dense.weight, dense.scale, max_bytes=n * k * 2 + 4
        )
        if weight is None:
            self.fallbacks += 1
            return None
        try:
            flat = x.view(rows, k)
        except RuntimeError:
            # A reshape copy of the full input is outside chunk scratch.
            self.fallbacks += 1
            return None
        if self.grouped:
            output = torch.empty((rows, n), device=x.device, dtype=torch.bfloat16)
            with vendor_math():
                for begin in range(0, rows, working_rows):
                    end = min(rows, begin + working_rows)
                    activation = self._activation(dense, flat[begin:end])
                    if activation is None:
                        self.fallbacks += 1
                        return None
                    partials = torch.bmm(
                        activation.reshape(end - begin, k // 32, 32).transpose(0, 1),
                        weight.reshape(n, k // 32, 32).permute(1, 2, 0),
                        out_dtype=torch.float32,
                    )
                    output[begin:end].copy_(dense.ops.ordered_groups(partials))
                    self.chunks += 1
                    # Release references before the next RHS allocation. Stream
                    # ordering protects queued reads while allocator blocks reuse.
                    del partials, activation
            output = output.reshape(*x.shape[:-1], n)
        else:
            output = torch.empty((rows, n), device=x.device, dtype=torch.bfloat16)
            for begin in range(0, rows, working_rows):
                end = min(rows, begin + working_rows)
                activation = self._activation(dense, flat[begin:end])
                if activation is None:
                    self.fallbacks += 1
                    return None
                output[begin:end].copy_(vendor_linear(activation, weight))
                self.chunks += 1
                del activation
            self.peak_output_bytes = max(self.peak_output_bytes, 2 * rows * n)
            output = output.reshape(*x.shape[:-1], n)
        self.calls += 1
        self.peak_workspace_bytes = max(self.peak_workspace_bytes, charge)
        return output

    @staticmethod
    def _activation(dense, x):
        values, scales = dense.ops.quantize(x.contiguous())
        if bool((scales > 246).any()):
            return None
        rows, k = x.shape
        factor = torch.ldexp(
            torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
        )
        return (
            (
                values.float().reshape(rows, k // 32, 32)
                * factor.reshape(rows, k // 32, 1)
            )
            .reshape(rows, k)
            .to(torch.bfloat16)
        )

    @contextmanager
    def scope(self, enabled):
        previous = self.active
        self.active = bool(enabled)
        try:
            yield
        finally:
            self.active = previous

    def stats(self):
        return dict(
            budget_bytes=self.budget,
            active=self.active,
            min_rows=self.min_rows,
            grouped=self.grouped,
            chunk_rows=self.chunk_rows if self.grouped else None,
            chunks=self.chunks,
            calls=self.calls,
            fallbacks=self.fallbacks,
            peak_workspace_bytes=self.peak_workspace_bytes,
            resident_weight_bytes=0,
            peak_returned_output_bytes=self.peak_output_bytes,
            workspace_includes_full_output=self.grouped,
            allow_admission=self.allow_admission,
        )
