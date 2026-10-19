"""CPU reconstruction screen of existing low-bit codecs on source FP4 slices."""

import ctypes
import hashlib
import json
import time
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint
from ds41_quantize import ExpertQuantizer

torch.set_num_threads(32)
library_path = Path(
    "/home/llm-server/llama.cpp/build/amd495/cpu-dev/bin/libggml-base.so.0.26.0"
)
lib = ctypes.CDLL(str(library_path))
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_init.restype = None
lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
lib.ggml_row_size.restype = ctypes.c_size_t
codecs = {}
for name, kind in (
    ("iq1_s", 19),
    ("iq1_m", 29),
    ("iq2_xxs", 16),
    ("iq2_xs", 17),
    ("iq2_s", 22),
):
    lib.ggml_quantize_init(kind)
    encode = getattr(lib, "quantize_" + name)
    encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    encode.restype = ctypes.c_size_t
    decode = getattr(lib, "dequantize_row_" + name)
    decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    decode.restype = None
    codecs[name] = (kind, encode, decode)

checkpoint = NativeCheckpoint("cache/official-1017.sqlite")
fp2 = ExpertQuantizer()
table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
records = []


def metrics(actual, expected):
    assert torch.isfinite(actual).all()
    delta = actual - expected
    return dict(
        nmse=float(delta.square().sum() / expected.square().sum().clamp_min(1e-30)),
        max_abs=float(delta.abs().max()),
    )


try:
    for layer, expert in ((0, 0), (36, 76), (39, 383)):
        for projection in ("w1", "w3", "w2"):
            prefix = f"layers.{layer}.ffn.experts.{expert}.{projection}"
            n, packed_k = checkpoint.info(prefix + ".weight")["shape"]
            rows = 8
            k = packed_k * 2
            packed = torch.frombuffer(
                bytearray(
                    checkpoint.read(prefix + ".weight", 0, rows * packed_k).read_bytes()
                ),
                dtype=torch.uint8,
            ).reshape(rows, packed_k)
            scales = torch.frombuffer(
                bytearray(
                    checkpoint.read(prefix + ".scale", 0, rows * (k // 32)).read_bytes()
                ),
                dtype=torch.uint8,
            ).reshape(rows, k // 32)
            codes = torch.stack((packed & 15, packed >> 4), -1).reshape(rows, k)
            source = (
                (
                    table[codes.long()].reshape(rows, k // 32, 32)
                    * torch.ldexp(
                        torch.ones_like(scales, dtype=torch.float32), scales.int() - 127
                    ).unsqueeze(-1)
                )
                .reshape(rows, k)
                .contiguous()
            )
            assert torch.isfinite(source).all()
            importance = torch.ones(k, dtype=torch.float32)
            variants = {}
            for name, (kind, encode, decode) in codecs.items():
                row_bytes = lib.ggml_row_size(kind, k)
                payload = torch.empty((rows, row_bytes), dtype=torch.uint8)
                decoded = torch.empty_like(source)
                start = time.monotonic()
                size = encode(
                    source.data_ptr(),
                    payload.data_ptr(),
                    rows,
                    k,
                    importance.data_ptr(),
                )
                assert size == payload.numel()
                elapsed = time.monotonic() - start
                for row in range(rows):
                    decode(payload[row].data_ptr(), decoded[row].data_ptr(), k)
                variants[name] = dict(
                    **metrics(decoded, source),
                    payload_bytes=payload.numel(),
                    bits_per_weight=payload.numel() * 8 / source.numel(),
                    encode_seconds=elapsed,
                )
            start = time.monotonic()
            packed_fp2 = fp2.quantize(packed, scales, workers=32)
            elapsed = time.monotonic() - start
            decoded = fp2.decode(packed_fp2)
            variants["rocmfp2s"] = dict(
                **metrics(decoded, source),
                payload_bytes=packed_fp2.numel(),
                bits_per_weight=packed_fp2.numel() * 8 / source.numel(),
                encode_seconds=elapsed,
            )
            records.append(
                dict(
                    layer=layer,
                    expert=expert,
                    projection=projection,
                    rows=rows,
                    k=k,
                    native_bytes=packed.numel() + scales.numel(),
                    codecs=variants,
                )
            )
    print(
        json.dumps(
            dict(
                status="SCREEN_COMPLETE",
                source_identity=checkpoint.metadata["source_identity"],
                library=str(library_path),
                library_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest(),
                records=records,
                scope="First eight rows of nine actual source expert matrices, uniform importance, CPU weight reconstruction only. IQ1 is not native FP1; no full-FFN, GPU backend or model quality approval.",
            ),
            indent=2,
        )
    )
finally:
    checkpoint.close()
