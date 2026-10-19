"""Isolated vector FP8 adapter versus current exact combined native profile."""

import ctypes
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from ds41_model import TargetRuntime
from ds41_native import NativeOps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runtime-dispatch", action="store_true")
args = parser.parse_args()
path = Path(
    "build/libds41_fp8_vector.so"
    if args.runtime_dispatch
    else "build/libds41_fp8_vector_probe.so"
)
library = ctypes.CDLL(str(path.resolve()))
project = library.ds41_fp8_vector
project.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
project.restype = ctypes.c_int
runtime = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=128,
    expert_budget=96 << 30,
    stable_routing=True,
    ordered_hc=True,
    native_linear_kernel="fp4_integer_fp8_tiled",
)
enabled = False
calls = 0
original = NativeOps.linear


def linear(self, q, scales, w, ws, *, bits):
    global calls
    if args.runtime_dispatch:
        return original(self, q, scales, w, ws, bits=bits)
    rows = q.numel() // q.shape[-1]
    if (
        not enabled
        or bits != 8
        or w.shape[0] < 2048
        or rows > 16
        or q.shape[-1] > 8192
        or q.data_ptr() % 4
        or w.data_ptr() % 4
    ):
        return original(self, q, scales, w, ws, bits=bits)
    # Experiment only: callers are the runtime's native FP8 modules. Production
    # integration must retain NativeOps' full rank/type/scale validation first.
    stream = self._validate([q, scales, w, ws])
    output = torch.empty(
        (*q.shape[:-1], w.shape[0]), dtype=torch.bfloat16, device=q.device
    )
    self._check(
        project(
            q.data_ptr(),
            scales.data_ptr(),
            w.data_ptr(),
            ws.data_ptr(),
            output.data_ptr(),
            rows,
            w.shape[0],
            q.shape[-1],
            4,
            stream,
        )
    )
    calls += 1
    return output


NativeOps.linear = linear
records = []
try:
    with torch.inference_mode():
        for prompt in (
            "Count from one to twenty, separated by commas:",
            "The capital of France is",
        ):
            ids = torch.tensor(
                [runtime.tokenizer.encode(prompt, add_special_tokens=True)],
                device="cuda",
            )
            teacher, reference = [], None

            def run(mode, warm=False):
                global enabled
                enabled = mode == "vector"
                runtime.reset()
                if args.runtime_dispatch:
                    runtime.set_native_linear_kernel(
                        "fp4_integer_fp8_vector" if enabled else "fp4_integer_fp8_tiled"
                    )
                before, before_calls = runtime.pool.stats()["loads"], calls
                if args.runtime_dispatch:
                    before_calls = runtime.native_kernel_stats()["dense"][
                        "fp8_vector_calls"
                    ]
                logits, times, tokens = [], [], []
                value = ids
                for step in range(6):
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    output, score, _ = runtime.forward(value, runtime.position)
                    torch.cuda.synchronize()
                    times.append(time.monotonic() - start)
                    tokens.append(int(output.item()))
                    logits.append(score.cpu())
                    if warm:
                        teacher.append(tokens[-1])
                    if teacher[step] == runtime.tokenizer.eos_token_id:
                        break
                    value = torch.tensor([[teacher[step]]], device="cuda")
                return dict(
                    mode=mode,
                    prompt=prompt,
                    logits=torch.cat(logits),
                    tokens=tokens,
                    prefill_tokens=ids.numel(),
                    prefill_tps=ids.numel() / times[0],
                    decode_tps=(len(times) - 1) / sum(times[1:]),
                    step_seconds=times,
                    expert_loads=runtime.pool.stats()["loads"] - before,
                    vector_calls=(
                        runtime.native_kernel_stats()["dense"]["fp8_vector_calls"]
                        - before_calls
                        if args.runtime_dispatch
                        else calls - before_calls
                    ),
                )

            run("reference", warm=True)
            for mode in ("reference", "vector", "vector", "reference"):
                result = run(mode)
                assert result["expert_loads"] == 0, result["expert_loads"]
                assert (result["vector_calls"] > 0) == (mode == "vector"), result
                logits = result.pop("logits")
                if reference is None:
                    reference = logits
                assert torch.equal(reference, logits), (
                    prompt,
                    mode,
                    (reference - logits).abs().max(),
                )
                result["logits_exact"] = True
                records.append(result)
                print(json.dumps(dict(progress=result)), flush=True)
    print(
        json.dumps(
            dict(
                status="PASS",
                runtime_dispatch=args.runtime_dispatch,
                records=records,
                source_identity=runtime.checkpoint.metadata["source_identity"],
                library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope="Two short teacher-forced prompts, stop at reference EOS, matched warm A/B/B/A against current integer-FP4/tiled-FP8/ordered-HC. Not long-context, MTP, adaptive or sustained quality/throughput acceptance.",
            ),
            indent=2,
        )
    )
finally:
    NativeOps.linear = original
    runtime.close()
