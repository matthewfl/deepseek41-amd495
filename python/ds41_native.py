"""Native HIP operators for the execution host; no PyTorch C++ ABI dependency.

Calls enqueue work on the caller's current stream. Packed weights remain in
original checkpoint formats. These initial kernels prioritize fidelity; batched
GEMV is not an optimized prefill GEMM implementation.
The explicit mxfp4_q8 candidate changes temporary FP4-projection activations
to Q8; it is never selected automatically.
"""

import ctypes
import hashlib
import math
import operator
from pathlib import Path
import torch


class NativeOps:
    def __init__(self, library=None, *, linear_kernel="reference"):
        self.library = ctypes.CDLL(
            str(
                library
                or Path(__file__).resolve().parents[1] / "build/libds41_native_ffi.so"
            )
        )
        pointer = ctypes.c_void_p
        self.library.ds41_activation_quant.argtypes = [
            pointer,
            pointer,
            pointer,
            ctypes.c_int,
            pointer,
        ]
        self.library.ds41_activation_quant.restype = ctypes.c_int
        self.library.ds41_expand_fp8_bf16.argtypes = (
            [pointer] * 4 + [ctypes.c_int] * 2 + [pointer]
        )
        self.library.ds41_expand_fp8_bf16.restype = ctypes.c_int
        self.library.ds41_expand_fp4_bf16.argtypes = (
            self.library.ds41_expand_fp8_bf16.argtypes
        )
        self.library.ds41_expand_fp4_bf16.restype = ctypes.c_int
        self.library.ds41_ordered_groups.argtypes = (
            [pointer] * 2 + [ctypes.c_int] * 3 + [pointer]
        )
        self.library.ds41_ordered_groups.restype = ctypes.c_int
        self.library.ds41_f32_linear.argtypes = (
            [pointer] * 3 + [ctypes.c_int] * 3 + [pointer]
        )
        self.library.ds41_f32_linear.restype = ctypes.c_int
        self.library.ds41_rms.argtypes = (
            [pointer] * 3 + [ctypes.c_int] * 4 + [ctypes.c_float, pointer]
        )
        self.library.ds41_rms.restype = ctypes.c_int
        self.library.ds41_row_rsqrt.argtypes = (
            [pointer] * 2 + [ctypes.c_int] * 2 + [ctypes.c_float, pointer]
        )
        self.library.ds41_row_rsqrt.restype = ctypes.c_int
        self.library.ds41_q8_activation.argtypes = [pointer] * 3 + [
            ctypes.c_int,
            pointer,
        ]
        self.library.ds41_q8_activation.restype = ctypes.c_int
        self.library.ds41_mxfp4_q8_linear.argtypes = (
            [pointer] * 5 + [ctypes.c_int] * 3 + [pointer]
        )
        self.library.ds41_mxfp4_q8_linear.restype = ctypes.c_int
        self.library.ds41_linear.argtypes = (
            [pointer] * 5 + [ctypes.c_int] * 4 + [pointer]
        )
        self.library.ds41_linear.restype = ctypes.c_int
        self.library.ds41_linear_tiled.argtypes = self.library.ds41_linear.argtypes
        self.library.ds41_linear_tiled.restype = ctypes.c_int
        self.set_linear_kernel(linear_kernel)
        self.library.ds41_fp2_linear.argtypes = (
            [pointer] * 4 + [ctypes.c_int] * 3 + [pointer]
        )
        self.library.ds41_fp2_linear.restype = ctypes.c_int
        self.library.ds41_bf16_linear.argtypes = (
            [pointer] * 3 + [ctypes.c_int] * 5 + [pointer]
        )
        self.library.ds41_bf16_linear.restype = ctypes.c_int
        self.library.ds41_hip_error.argtypes = [ctypes.c_int]
        self.library.ds41_hip_error.restype = ctypes.c_char_p

    def set_linear_kernel(self, name):
        if name not in (
            "reference",
            "fp8_tiled",
            "mxfp4_q8",
            "fp4_integer",
            "fp4_integer_fp8_tiled",
            "fp4_integer_fp8_vector",
        ):
            raise ValueError("unknown native linear kernel")
        if name in (
            "fp4_integer",
            "fp4_integer_fp8_tiled",
            "fp4_integer_fp8_vector",
        ) and not hasattr(self, "integer_fp4_library"):
            library = ctypes.CDLL(
                str(
                    Path(__file__).resolve().parents[1] / "build/libds41_integer_fp4.so"
                )
            )
            library.ds41_fp4_integer_prepare.argtypes = (
                [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            )
            library.ds41_fp4_integer_prepare.restype = ctypes.c_int
            library.ds41_fp4_integer_project.argtypes = (
                [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            )
            library.ds41_fp4_integer_project.restype = ctypes.c_int
            self.integer_fp4_library = library
        if name == "fp4_integer_fp8_vector" and not hasattr(self, "fp8_vector_library"):
            path = Path(__file__).resolve().parents[1] / "build/libds41_fp8_vector.so"
            library = ctypes.CDLL(str(path))
            library.ds41_fp8_vector.argtypes = (
                [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            )
            library.ds41_fp8_vector.restype = ctypes.c_int
            self.fp8_vector_library = library
            self.fp8_vector_identity = hashlib.sha256(path.read_bytes()).hexdigest()
            self.fp8_vector_calls = self.fp8_vector_fallbacks = 0
        self.linear_kernel = name

    def kernel_stats(self):
        return dict(
            profile=self.linear_kernel,
            fp8_vector_selected=self.linear_kernel == "fp4_integer_fp8_vector",
            fp8_vector_calls=getattr(self, "fp8_vector_calls", 0),
            fp8_vector_fallbacks=getattr(self, "fp8_vector_fallbacks", 0),
            fp8_vector_library_sha256=getattr(self, "fp8_vector_identity", None),
        )

    def _check(self, status):
        if status:
            raise RuntimeError(self.library.ds41_hip_error(status).decode())

    @staticmethod
    def _validate(tensors):
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            raise ValueError("native operators currently support inference only")
        device = tensors[0].device
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError("native operators require tensors on the current GPU")
        stream = torch.cuda.current_stream(device)
        for tensor in tensors:
            if tensor.device != device or not tensor.is_contiguous():
                raise ValueError(
                    "native operands must be contiguous and on the same GPU"
                )
            tensor.record_stream(stream)
        return stream.cuda_stream

    def quantize(self, x):
        if x.dtype != torch.bfloat16 or x.ndim < 1 or not x.numel() or x.shape[-1] % 32:
            raise ValueError(
                "quantization requires nonempty BF16 rows with width divisible by 32"
            )
        if x.numel() // 32 > (2**31 - 1) // 32:
            raise ValueError("activation exceeds kernel indexing limit")
        stream = self._validate([x])
        values = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty(
            (*x.shape[:-1], x.shape[-1] // 32), dtype=torch.uint8, device=x.device
        )
        self._check(
            self.library.ds41_activation_quant(
                x.data_ptr(),
                values.data_ptr(),
                scales.data_ptr(),
                x.numel() // 32,
                stream,
            )
        )
        return values, scales

    def fp4_q8(self, x, weights, weight_scales):
        """Experimental Q8 activations with unchanged official FP4 weights."""
        if x.ndim < 1 or x.dtype != torch.bfloat16 or weights.ndim != 2:
            raise ValueError("MXFP4/Q8 requires BF16 inputs and a packed matrix")
        inputs, outputs = x.shape[-1], weights.shape[0]
        rows = math.prod(x.shape[:-1])
        if (
            not 0 < inputs < 2**31
            or inputs % 32
            or not 0 < outputs <= 2**31 - 4
            or not 0 < rows <= 65535
            or x.numel() > 2**31 - 1
            or weights.shape[1] != inputs // 2
        ):
            raise ValueError("invalid MXFP4/Q8 geometry")
        if weights.dtype not in (torch.int8, torch.uint8, torch.float4_e2m1fn_x2):
            raise ValueError("original packed E2M1 weights required")
        if weight_scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or tuple(
            weight_scales.shape
        ) != (outputs, inputs // 32):
            raise ValueError("original expert E8M0 scale layout required")
        stream = self._validate([x, weights, weight_scales])
        values = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty(
            (*x.shape[:-1], inputs // 32), device=x.device, dtype=torch.float32
        )
        output = torch.empty(
            (*x.shape[:-1], outputs), device=x.device, dtype=torch.bfloat16
        )
        self._check(
            self.library.ds41_q8_activation(
                x.data_ptr(),
                values.data_ptr(),
                scales.data_ptr(),
                x.numel() // 32,
                stream,
            )
        )
        self._check(
            self.library.ds41_mxfp4_q8_linear(
                values.data_ptr(),
                scales.data_ptr(),
                weights.data_ptr(),
                weight_scales.data_ptr(),
                output.data_ptr(),
                rows,
                outputs,
                inputs,
                stream,
            )
        )
        return output

    def expand_fp8_bf16(self, weights, scales):
        """Checked derived representation; None means lossless expansion failed."""
        if weights.ndim != 2 or weights.dtype != torch.float8_e4m3fn:
            raise ValueError("native FP8 matrix required")
        n, k = weights.shape
        if not n or not k or k % 32 or weights.numel() > 2**31 - 1:
            raise ValueError("invalid FP8 expansion geometry")
        if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or tuple(
            scales.shape
        ) != ((n + 31) // 32, k // 32):
            raise ValueError("invalid FP8 tile-scale layout")
        stream = self._validate([weights, scales])
        output = torch.empty((n, k), device=weights.device, dtype=torch.bfloat16)
        invalid = torch.zeros(1, device=weights.device, dtype=torch.int32)
        self._check(
            self.library.ds41_expand_fp8_bf16(
                weights.data_ptr(),
                scales.data_ptr(),
                output.data_ptr(),
                invalid.data_ptr(),
                n,
                k,
                stream,
            )
        )
        return None if int(invalid.item()) else output

    def expand_fp4_bf16(self, weights, scales, *, max_bytes):
        """Checked derived representation; None means lossless expansion failed."""
        if weights.ndim != 2 or weights.dtype not in (
            torch.uint8,
            torch.int8,
            torch.float4_e2m1fn_x2,
        ):
            raise ValueError("packed FP4 matrix required")
        n, packed_k = weights.shape
        k = packed_k * 2
        if n * k * 2 + 4 > operator.index(max_bytes):
            raise MemoryError("FP4 expansion exceeds admitted workspace")
        if not n or not k or k % 32 or n * k > 2**31 - 1:
            raise ValueError("invalid FP4 expansion geometry")
        if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or tuple(
            scales.shape
        ) != (n, k // 32):
            raise ValueError("invalid FP4 row-scale layout")
        stream = self._validate([weights, scales])
        output = torch.empty((n, k), device=weights.device, dtype=torch.bfloat16)
        invalid = torch.zeros(1, device=weights.device, dtype=torch.int32)
        self._check(
            self.library.ds41_expand_fp4_bf16(
                weights.data_ptr(),
                scales.data_ptr(),
                output.data_ptr(),
                invalid.data_ptr(),
                n,
                k,
                stream,
            )
        )
        return None if int(invalid.item()) else output

    def ordered_groups(self, partials):
        """Sequential F32 group additions followed by one BF16 rounding."""
        if (
            partials.dtype != torch.float32
            or partials.ndim != 3
            or not all(partials.shape)
            or partials.numel() > 2**31 - 1
        ):
            raise ValueError("nonempty bounded F32 group/row/output tensor required")
        stream = self._validate([partials])
        groups, rows, outputs = partials.shape
        result = torch.empty(
            (rows, outputs), device=partials.device, dtype=torch.bfloat16
        )
        self._check(
            self.library.ds41_ordered_groups(
                partials.data_ptr(), result.data_ptr(), groups, rows, outputs, stream
            )
        )
        return result

    def f32_linear(self, x, weight):
        """Full F32 operands/output with a fixed per-row reduction order."""
        if (
            x.ndim < 1
            or weight.ndim != 2
            or x.dtype != torch.float32
            or weight.dtype != torch.float32
            or x.shape[-1] != weight.shape[1]
        ):
            raise ValueError("matching F32 matrix operands required")
        inputs, outputs = x.shape[-1], weight.shape[0]
        rows = math.prod(x.shape[:-1])
        if (
            not 0 < inputs <= 2**31 - 33
            or not 0 < outputs <= 2**31 - 4
            or not 0 < rows <= 65535
        ):
            raise ValueError("invalid F32 projection geometry")
        stream = self._validate([x, weight])
        output = torch.empty(
            (*x.shape[:-1], outputs), device=x.device, dtype=torch.float32
        )
        self._check(
            self.library.ds41_f32_linear(
                x.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                rows,
                outputs,
                inputs,
                stream,
            )
        )
        return output

    def row_rsqrt(self, x, eps):
        if x.ndim < 1 or x.dtype != torch.float32 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("finite positive epsilon and F32 rows required")
        width, rows = x.shape[-1], math.prod(x.shape[:-1])
        if not 0 < width <= 2**31 - 257 or not 0 < rows <= 65535:
            raise ValueError("invalid RMS geometry")
        stream = self._validate([x])
        result = torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)
        self._check(
            self.library.ds41_row_rsqrt(
                x.data_ptr(), result.data_ptr(), rows, width, eps, stream
            )
        )
        return result

    def rms(self, x, weight, eps):
        if (
            x.ndim < 1
            or weight.ndim != 1
            or x.shape[-1] != weight.shape[0]
            or x.dtype not in (torch.bfloat16, torch.float32)
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError(
                "matching BF16/F32 RMS operands and positive epsilon required"
            )
        width, rows = x.shape[-1], math.prod(x.shape[:-1])
        if not 0 < width <= 2**31 - 257 or not 0 < rows <= 65535:
            raise ValueError("invalid RMS geometry")
        stream = self._validate([x, weight])
        output = torch.empty_like(x)
        self._check(
            self.library.ds41_rms(
                x.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                rows,
                width,
                int(x.dtype == torch.float32),
                int(weight.dtype == torch.float32),
                eps,
                stream,
            )
        )
        return output

    def fp2_linear(self, values, activation_scales, weights):
        """Explicit ROCMFP2S operator, retaining native block32 FP8 inputs."""
        if values.ndim < 1 or weights.ndim != 3 or weights.dtype != torch.uint8:
            raise ValueError("invalid FP2S rank/dtype")
        inputs, outputs = values.shape[-1], weights.shape[0]
        rows = math.prod(values.shape[:-1])
        if (
            not 0 < inputs <= 8192
            or inputs % 32
            or not 0 < outputs <= 2**31 - 4
            or not 0 < rows <= 65535
        ):
            raise ValueError("invalid FP2S dimensions")
        if values.dtype != torch.float8_e4m3fn or tuple(weights.shape[1:]) != (
            inputs // 32,
            10,
        ):
            raise ValueError("FP2S weight/activation format mismatch")
        if activation_scales.dtype not in (torch.uint8, torch.float8_e8m0fnu) or tuple(
            activation_scales.shape
        ) != (*values.shape[:-1], inputs // 32):
            raise ValueError("invalid FP2S activation scales")
        stream = self._validate([values, activation_scales, weights])
        result = torch.empty(
            (*values.shape[:-1], outputs), dtype=torch.bfloat16, device=values.device
        )
        self._check(
            self.library.ds41_fp2_linear(
                values.data_ptr(),
                activation_scales.data_ptr(),
                weights.data_ptr(),
                result.data_ptr(),
                rows,
                outputs,
                inputs,
                stream,
            )
        )
        return result

    def linear(self, values, activation_scales, weights, weight_scales, *, bits):
        if bits not in (4, 8) or values.ndim < 1 or weights.ndim != 2:
            raise ValueError("invalid native linear rank/format")
        inputs = values.shape[-1]
        outputs = weights.shape[0]
        rows = math.prod(values.shape[:-1])
        if (
            not inputs
            or inputs % 32
            or not outputs
            or outputs > 2**31 - 4
            or inputs > 2**31 - 1
            or not 0 < rows <= 65535
        ):
            raise ValueError("native linear dimensions exceed kernel limits")
        if values.dtype != torch.float8_e4m3fn:
            raise ValueError("activations must be E4M3 FP8")
        if weights.shape[1] != inputs // (2 if bits == 4 else 1):
            raise ValueError("native weight dimensions do not match input")
        if bits == 8 and weights.dtype != torch.float8_e4m3fn:
            raise ValueError("dense weights must be E4M3 FP8")
        if bits == 4 and weights.dtype not in (
            torch.int8,
            torch.uint8,
            torch.float4_e2m1fn_x2,
        ):
            raise ValueError("expert weights must be packed E2M1 bytes")
        scale_types = (torch.uint8, torch.float8_e8m0fnu)
        expected_as = (*values.shape[:-1], inputs // 32)
        expected_ws = (outputs if bits == 4 else (outputs + 31) // 32, inputs // 32)
        if (
            activation_scales.dtype not in scale_types
            or weight_scales.dtype not in scale_types
            or tuple(activation_scales.shape) != expected_as
            or tuple(weight_scales.shape) != expected_ws
        ):
            raise ValueError("invalid native scale layout")
        stream = self._validate([values, activation_scales, weights, weight_scales])
        output = torch.empty(
            (*values.shape[:-1], outputs), dtype=torch.bfloat16, device=values.device
        )
        # Bounded temporary representation; larger prefills keep the reference
        # path. Source activation/weight formats and output shape are unchanged.
        if (
            bits == 4
            and self.linear_kernel
            in ("fp4_integer", "fp4_integer_fp8_tiled", "fp4_integer_fp8_vector")
            and values.numel() <= (2**31 - 1)
            and values.numel() * 3 <= (16 << 20)
            and outputs <= 2**31 - 16
            and weights.data_ptr() % 16 == 0
        ):
            digits = torch.empty(
                (values.numel() * 3 // 4,), device=values.device, dtype=torch.int32
            )
            self._check(
                self.integer_fp4_library.ds41_fp4_integer_prepare(
                    values.data_ptr(), digits.data_ptr(), rows, inputs, stream
                )
            )
            self._check(
                self.integer_fp4_library.ds41_fp4_integer_project(
                    values.data_ptr(),
                    digits.data_ptr(),
                    activation_scales.data_ptr(),
                    weights.data_ptr(),
                    weight_scales.data_ptr(),
                    output.data_ptr(),
                    rows,
                    outputs,
                    inputs,
                    stream,
                )
            )
            return output
        if bits == 8 and self.linear_kernel == "fp4_integer_fp8_vector":
            if (
                outputs >= 2048
                and inputs <= 8192
                and rows <= 16
                and not (values.data_ptr() % 4 or weights.data_ptr() % 4)
            ):
                self._check(
                    self.fp8_vector_library.ds41_fp8_vector(
                        values.data_ptr(),
                        activation_scales.data_ptr(),
                        weights.data_ptr(),
                        weight_scales.data_ptr(),
                        output.data_ptr(),
                        rows,
                        outputs,
                        inputs,
                        4,
                        stream,
                    )
                )
                self.fp8_vector_calls += 1
                return output
            self.fp8_vector_fallbacks += 1
        function = (
            self.library.ds41_linear_tiled
            if bits == 8
            and inputs <= 8192
            and self.linear_kernel
            in ("fp8_tiled", "fp4_integer_fp8_tiled", "fp4_integer_fp8_vector")
            else self.library.ds41_linear
        )
        self._check(
            function(
                values.data_ptr(),
                activation_scales.data_ptr(),
                weights.data_ptr(),
                weight_scales.data_ptr(),
                output.data_ptr(),
                rows,
                outputs,
                inputs,
                bits,
                stream,
            )
        )
        return output

    def bf16_linear(self, x, weight, *, output_dtype=torch.bfloat16):
        if (
            x.dtype not in (torch.bfloat16, torch.float32)
            or weight.dtype != torch.bfloat16
            or output_dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("invalid native BF16 dense input/output dtype")
        if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
            raise ValueError("invalid native BF16 dense shape")
        inputs, outputs = x.shape[-1], weight.shape[0]
        rows = math.prod(x.shape[:-1])
        if (
            not 0 < inputs <= 2**31 - 33
            or not 0 < outputs <= 2**31 - 4
            or not 0 < rows <= 65535
        ):
            raise ValueError("native BF16 dense dimensions exceed kernel limits")
        stream = self._validate([x, weight])
        output = torch.empty(
            (*x.shape[:-1], outputs), dtype=output_dtype, device=x.device
        )
        self._check(
            self.library.ds41_bf16_linear(
                x.data_ptr(),
                weight.data_ptr(),
                output.data_ptr(),
                rows,
                outputs,
                inputs,
                x.dtype == torch.float32,
                output_dtype == torch.float32,
                stream,
            )
        )
        return output
