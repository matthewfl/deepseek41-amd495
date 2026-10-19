"""Existing low-bit codecs: complete actual expert FFN screen, not a serving backend."""

import ctypes
import argparse
import hashlib
import json
import time
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import torch.nn.functional as F
from ds41_checkpoint import NativeCheckpoint
from ds41_gpu_experts import NativeExpertModule
from ds41_native import NativeOps
from ds41_quantize import ExpertQuantizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--codecs",
    nargs="+",
    choices=("rocmfp2s", "rocmfp3", "iq2_xs", "iq2_s", "iq3_s"),
    default=("rocmfp2s", "iq2_xs", "iq2_s"),
)
parser.add_argument("--expert", type=int, help="routed expert in the saved capture")
args = parser.parse_args()

torch.set_num_threads(32)
torch.backends.cuda.matmul.allow_tf32 = False
library_path = Path(
    "/home/llm-server/llama.cpp/build/amd495/cpu-dev/bin/libggml-base.so.0.26.0"
)
lib = ctypes.CDLL(str(library_path))
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_init.restype = None
lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
lib.ggml_row_size.restype = ctypes.c_size_t
codecs = {}
for name, kind in (("iq2_xs", 17), ("iq2_s", 22), ("iq3_s", 21)):
    if name not in args.codecs:
        continue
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
ops = NativeOps()
quantizer = ExpertQuantizer()
if "rocmfp3" in args.codecs:
    fp3_encode = quantizer.library.rocmfpx_quantize_fp3
    fp3_encode.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int64] * 2 + [ctypes.c_void_p]
    )
    fp3_encode.restype = ctypes.c_size_t
    fp3_decode = quantizer.library.rocmfpx_dequantize_row_fp3
    fp3_decode.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int64]
    fp3_decode.restype = None
data = torch.load("cache/gate36-replay-case.pt", map_location="cpu", weights_only=True)


def activation(x):
    q, s = ops.quantize(x.contiguous())
    k = x.shape[-1]
    factor = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.int() - 127)
    return (q.float().reshape(-1, k // 32, 32) * factor.unsqueeze(-1)).reshape_as(x)


def error(actual, expected):
    assert torch.isfinite(actual).all()
    return float(
        (actual.float() - expected.float()).square().sum()
        / expected.float().square().sum().clamp_min(1e-30)
    )


def ggml_roundtrip(name, weight, importance):
    rows, k = weight.shape
    if name == "rocmfp3":
        encode, decode = fp3_encode, fp3_decode
        row_bytes = k // 32 * 14
    else:
        kind, encode, decode = codecs[name]
        row_bytes = lib.ggml_row_size(kind, k)
    payload = torch.empty((rows, row_bytes), dtype=torch.uint8)
    decoded = torch.empty_like(weight)

    def work(row):
        size = encode(
            weight[row].data_ptr(), payload[row].data_ptr(), 1, k, importance.data_ptr()
        )
        if size != row_bytes:
            raise RuntimeError("codec row size mismatch")
        decode(payload[row].data_ptr(), decoded[row].data_ptr(), k)

    with ThreadPoolExecutor(max_workers=32) as workers:
        list(workers.map(work, range(rows)))
    assert torch.isfinite(decoded).all()
    return decoded, payload.numel()


try:
    assert checkpoint.metadata["source_identity"] == data["source_identity"]
    capture = data["captures"][0]
    ids, counts = capture["indices"].flatten().unique(return_counts=True)
    expert = int(ids[counts.argmax()]) if args.expert is None else args.expert
    if not 0 <= expert < 384:
        raise ValueError("main expert must be 0..383")
    row, slot = torch.where(capture["indices"] == expert)
    x = capture["x"][row].cuda()
    routing = capture["weights"][row, slot, None].cuda()
    assert len(x) >= 8, "saved expert needs at least eight routed rows"
    training = 4
    matrices = {}
    source = {}
    for name in ("w1", "w3", "w2"):
        dense = checkpoint.linear(
            f'layers.{data["layer"]}.ffn.experts.{expert}.{name}', max_bytes=64 << 20
        )
        matrices[name] = (dense.weight, dense.scale)
        expanded = ops.expand_fp4_bf16(dense.weight, dense.scale, max_bytes=32 << 20)
        assert expanded is not None
        source[name] = expanded.float().cpu().contiguous()
    config = json.loads(
        (Path(checkpoint.metadata["source_root"]) / "inference/config.json").read_text()
    )
    reference = NativeExpertModule(
        matrices, ops, data["source_identity"], limit=config["swiglu_limit"]
    )
    with torch.inference_mode():
        hidden = reference.calibration_hidden(x[:training], routing[:training])
        importance_input = (
            (activation(x[:training]).square() * routing[:training].square())
            .mean(0)
            .cpu()
            .contiguous()
        )
        importance_hidden = activation(hidden).square().mean(0).cpu().contiguous()
        expected = reference(x[training:], routing[training:])
        importance = dict(
            w1=importance_input, w3=importance_input, w2=importance_hidden
        )

        def evaluate(weights):
            def projection(name, value):
                return F.linear(activation(value), weights[name]).to(torch.bfloat16)

            value = x[training:]
            gate = projection("w1", value).float().clamp_max(config["swiglu_limit"])
            up = (
                projection("w3", value)
                .float()
                .clamp(-config["swiglu_limit"], config["swiglu_limit"])
            )
            mid = (F.silu(gate) * up * routing[training:]).to(torch.bfloat16)
            return projection("w2", mid)

        native_weights = {name: w.cuda() for name, w in source.items()}
        native_bytes = {
            name: w.numel() + s.numel() for name, (w, s) in matrices.items()
        }
        control = evaluate(native_weights)
        control_error = error(control, expected)
        assert (
            control_error < 1e-5
        ), "decoded-native arithmetic control changed too much"
        records = []
        for name in args.codecs:
            for fitted in (False, True):
                started = time.monotonic()
                weights = {}
                total_bytes = 0
                quantized_bytes = {}
                for projection, weight in source.items():
                    imp = (
                        importance[projection]
                        if fitted
                        else torch.ones(weight.shape[1])
                    )
                    if name == "rocmfp2s":
                        w, s = matrices[projection]
                        packed = quantizer.quantize(
                            w.cpu(), s.cpu(), importance=imp, workers=32
                        )
                        decoded = quantizer.decode(packed)
                        size = packed.numel()
                    else:
                        decoded, size = ggml_roundtrip(name, weight, imp)
                    total_bytes += size
                    quantized_bytes[projection] = size
                    weights[projection] = decoded.cuda()
                    print(
                        json.dumps(
                            dict(
                                codec=name,
                                fitted=fitted,
                                projection=projection,
                                elapsed=time.monotonic() - started,
                            )
                        ),
                        flush=True,
                    )
                actual = evaluate(weights)
                ablations = []
                for count in (1, 2):
                    for subset in itertools.combinations(source, count):
                        mixed = {
                            projection: (
                                weights[projection]
                                if projection in subset
                                else native_weights[projection]
                            )
                            for projection in source
                        }
                        ablations.append(
                            dict(
                                quantized_projections=list(subset),
                                payload_bytes=sum(
                                    (
                                        quantized_bytes[p]
                                        if p in subset
                                        else native_bytes[p]
                                    )
                                    for p in source
                                ),
                                heldout_ffn_nmse=error(evaluate(mixed), expected),
                            )
                        )
                record = dict(
                    codec=name,
                    activation_fitted=fitted,
                    payload_bytes=total_bytes,
                    heldout_ffn_nmse=error(actual, expected),
                    projection_ablations=ablations,
                    encode_and_screen_seconds=time.monotonic() - started,
                )
                records.append(record)
                print(json.dumps(dict(progress=record)), flush=True)
        print(
            json.dumps(
                dict(
                    status="SCREEN_COMPLETE",
                    source_identity=data["source_identity"],
                    layer=data["layer"],
                    expert=expert,
                    training_rows=training,
                    validation_rows=len(x) - training,
                    decoded_native_control_nmse=control_error,
                    records=records,
                    library_sha256=hashlib.sha256(
                        library_path.read_bytes()
                    ).hexdigest(),
                    rocmfpx_library_sha256=hashlib.sha256(
                        Path(quantizer.library._name).read_bytes()
                    ).hexdigest(),
                    native_library_sha256=hashlib.sha256(
                        Path(ops.library._name).read_bytes()
                    ).hexdigest(),
                    scope="One actual expert; disjoint rows from one request, insufficient independent-request coverage for approval. Shared source FP8 activation quantization, decoded F32 projection oracle with BF16 outputs. Not packed low-bit GPU kernels, model quality or throughput acceptance.",
                ),
                indent=2,
            ),
            flush=True,
        )
finally:
    checkpoint.close()
