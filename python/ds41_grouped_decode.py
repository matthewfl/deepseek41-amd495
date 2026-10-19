"""Experimental grouped attention-output decode using a bounded derived cache.

Source FP8/E8M0 weights stay intact. Native expansion validates that BF16 carries
exactly the same scaled values. Activations retain native per32 FP8 QAT. Batch
matmul/compiled reduction changes accumulation order and needs model approval.
"""

import math
import operator
import statistics
import time
import torch
from ds41_vendor import DenseVendorCache, vendor_math
from ds41_routed_wmma import RoutedWmma


def grouped_dot(activation, weight):
    return (
        (activation.float().unsqueeze(-2) * weight.float()).sum(-1).to(torch.bfloat16)
    )


class _DenseProjection:
    """Non-module view: avoid registering a module cycle around NativeLinear."""

    groups = 1

    def __init__(self, dense):
        self.dense = dense
        self.rows_per_group = dense.weight.shape[0]

    def native_forward(self, x):
        return self.dense.native_forward(x.squeeze(-2)).unsqueeze(-2)


class GroupedDecode:
    def __init__(
        self, budget, *, ops=None, mode="autotune", max_rows=16, compute_rows=0
    ):
        if mode not in ("bmm", "compiled", "autotune"):
            raise ValueError("grouped decode mode must be bmm, compiled or autotune")
        self.max_rows = operator.index(max_rows)
        if not 1 <= self.max_rows <= 16:
            raise ValueError("grouped decode supports1..16rows")
        self.compute_rows = operator.index(compute_rows)
        if self.compute_rows and (
            not self.max_rows <= self.compute_rows <= 16 or mode != "bmm"
        ):
            raise ValueError(
                "fixed compute rows require BMM and max_rows<=compute_rows<=16"
            )
        self.weights = DenseVendorCache(budget, active=True)
        self.quantizer = RoutedWmma(ops=ops)
        self.mode = mode
        self.compiled = (
            torch.compile(
                grouped_dot,
                backend="inductor",
                fullgraph=True,
                dynamic=True,
                options={"triton.cudagraphs": False, "emulate_precision_casts": True},
            )
            if mode in ("compiled", "autotune")
            else None
        )
        self.calls = self.fallbacks = 0
        self.active = True
        self.decisions = {}
        self.tuning_seconds = 0.0

    def linear(self, dense, x):
        """Small dense projection with the same bounded weights and autotuner."""
        if x.ndim < 1 or dense.bits != 8:
            raise ValueError("FP8 dense projection requires an input dimension")
        if not 1 <= math.prod(x.shape[:-1]) <= self.max_rows:
            return None
        result = self(_DenseProjection(dense), x.unsqueeze(-2))
        return None if result is None else result.squeeze(-2)

    @torch.inference_mode()
    def __call__(self, projection, x):
        self.weights._check()
        dense = projection.dense
        if (
            x.ndim < 2
            or x.dtype != torch.bfloat16
            or x.device != dense.weight.device
            or x.shape[-2:] != (projection.groups, dense.weight.shape[1])
        ):
            raise ValueError("grouped decode requires matching BF16 input/groups")
        rows = math.prod(x.shape[:-2])
        if (
            not self.active
            or not self.weights.active
            or not self.weights.allow_admission
            or not 1 <= rows <= self.max_rows
            or x.shape[-1] % 64
        ):
            self.fallbacks += 1
            return None
        key = (rows, projection.groups, projection.rows_per_group, x.shape[-1])
        if self.mode == "autotune" and (
            self.decisions.get(key, {}).get("mode") == "native"
            or (key not in self.decisions and len(self.decisions) >= 64)
        ):
            self.fallbacks += 1
            return None
        weight = self.weights._weight(dense)
        if weight is None:
            self.fallbacks += 1
            return None
        weight = weight.reshape(projection.groups, projection.rows_per_group, -1)

        def candidate(mode):
            # Measure/execute the complete adapter, including QAT and dispatch.
            flat = x.reshape(rows * projection.groups, x.shape[-1]).contiguous()
            activation = self.quantizer.quantized_input(flat, fallback_on_overflow=True)
            if activation is None:
                return None
            activation = activation.reshape(rows, projection.groups, -1)
            if self.compute_rows and rows < self.compute_rows:
                padded = torch.zeros(
                    (self.compute_rows, projection.groups, x.shape[-1]),
                    dtype=activation.dtype,
                    device=activation.device,
                )
                padded[:rows].copy_(activation)
                activation = padded
            if mode == "compiled":
                result = self.compiled(activation, weight)
            else:
                with vendor_math():
                    result = torch.bmm(
                        activation.transpose(0, 1), weight.transpose(1, 2)
                    ).transpose(0, 1)
            return result[:rows].reshape(*x.shape[:-1], projection.rows_per_group)

        mode = self.mode
        if mode == "autotune":
            if key not in self.decisions:
                started = time.monotonic()
                reference = projection.native_forward(x)
                valid = {"native": True}
                errors = {}
                for choice in ("bmm", "compiled"):
                    value = candidate(choice)
                    if value is None:
                        valid[choice] = False
                        errors[choice] = "activation_not_representable_in_BF16"
                        continue
                    error = (
                        value.float() - reference.float()
                    ).square().sum() / reference.float().square().sum().clamp_min(1e-30)
                    sampled_error = float(error)
                    errors[choice] = (
                        sampled_error if math.isfinite(sampled_error) else None
                    )
                    valid[choice] = (
                        bool(torch.isfinite(value).all())
                        and math.isfinite(sampled_error)
                        and sampled_error <= 1e-6
                    )
                timings = {name: [] for name in valid}
                wall_timings = {name: [] for name in valid}
                for choice in (
                    "native",
                    "bmm",
                    "compiled",
                    "compiled",
                    "bmm",
                    "native",
                ):
                    if not valid[choice]:
                        continue
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                        enable_timing=True
                    )
                    torch.cuda.synchronize()
                    wall_started = time.monotonic()
                    start.record()
                    # Include normal validation, cache lookup and dispatch for
                    # candidates. Small GEMVs can lose their GPU-only gain in
                    # this Python work. A provisional decision prevents nested
                    # tuning; it never survives an error or counts as traffic.
                    # Average a short burst so a single Python scheduling pause
                    # does not dominate admission for sub-millisecond kernels.
                    if choice == "native":
                        for _ in range(3):
                            value = projection.native_forward(x)
                    else:
                        calls, fallbacks = self.calls, self.fallbacks
                        self.decisions[key] = {"mode": choice}
                        try:
                            for _ in range(3):
                                value = self(projection, x)
                        finally:
                            self.decisions.pop(key)
                            self.calls, self.fallbacks = calls, fallbacks
                    end.record()
                    end.synchronize()
                    timings[choice].append(start.elapsed_time(end) / 3)
                    wall_timings[choice].append(
                        (time.monotonic() - wall_started) * 1000 / 3
                    )
                medians = {
                    name: statistics.median(values)
                    for name, values in timings.items()
                    if values
                }
                wall_medians = {
                    name: statistics.median(values)
                    for name, values in wall_timings.items()
                    if values
                }
                selected = min(wall_medians, key=wall_medians.get)
                if (
                    medians[selected] > medians["native"] / 1.15
                    or wall_medians[selected] > wall_medians["native"] / 1.15
                ):
                    selected = "native"
                self.decisions[key] = dict(
                    mode=selected,
                    median_gpu_ms=medians,
                    median_wall_ms=wall_medians,
                    sampled_nmse=errors,
                    qualification="operator sample only; no model approval",
                )
                self.tuning_seconds += time.monotonic() - started
            mode = self.decisions[key]["mode"]
            if mode == "native":
                self.fallbacks += 1
                return None
        result = candidate(mode)
        if result is None:
            self.fallbacks += 1
            return None
        self.calls += 1
        return result

    def stats(self):
        return dict(
            mode="grouped_output_" + self.mode,
            calls=self.calls,
            fallbacks=self.fallbacks,
            max_rows=self.max_rows,
            compute_rows=self.compute_rows,
            tuning_seconds=self.tuning_seconds,
            decisions=[
                dict(geometry=list(key), **value)
                for key, value in self.decisions.items()
            ],
            derived_weights=self.weights.stats(),
            activation="native_per32_fp8_roundtrip_bf16",
            weight_expansion="lossless_validated",
            accumulation="experimental_F32_batched_or_parallel",
        )

    def set_budget(self, budget, *, reclaim=False):
        self.weights.set_budget(budget, reclaim=reclaim)

    def set_admission(self, enabled, *, reclaim=False):
        self.weights.set_admission(enabled, reclaim=reclaim)

    def close(self):
        self.weights.close()
