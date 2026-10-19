"""Isolated compiled HC mixes, existing native kernels and stable source routing."""

import json
import argparse
import ctypes
from pathlib import Path
import time
from types import MethodType
import torch
import torch.nn.functional as F
from ds41_model import TargetRuntime
from ds41_compiled import (
    CompiledMath,
    hc_mixes_packed,
    hc_packed4,
    hc_mixes as source_hc_mixes,
)
from ds41_official_kernels import hc_split_sinkhorn
from ds41_quality import distribution_metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--variant",
    choices=("full", "strict", "split_strict", "ordered", "integrated"),
    default="full",
)
args = parser.parse_args()
r = TargetRuntime(
    "cache/official-1017.sqlite",
    max_context=128,
    expert_budget=96 << 30,
    stable_routing=True,
    native_linear_kernel="fp4_integer_fp8_tiled",
    ordered_hc=args.variant == "integrated",
)
compiled = CompiledMath(hc_strategy="short_reduction")
strict_options = {
    "triton.cudagraphs": False,
    "max_fusion_size": 4096,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
    "eager_numerics.disable_ftz": True,
}
if args.variant in ("strict", "split_strict"):
    strict_fn = torch.compile(
        hc_packed4 if args.variant == "split_strict" else hc_mixes_packed,
        backend="inductor",
        fullgraph=True,
        options=strict_options,
    )
if args.variant == "ordered":
    ordered_library = ctypes.CDLL(
        str(Path("build/libds41_hc_vector_probe.so").resolve())
    )
    ordered = ordered_library.ds41_hc_ordered_projection64
    ordered.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    ordered.restype = ctypes.c_int
blocks = list(r.model.layers)


def mixes(block, x, fn, scale, base):
    if args.variant == "ordered":
        value = x.flatten(2).float().contiguous()
        normalization = torch.rsqrt(
            value.square().mean(-1, keepdim=True) + block.norm_eps
        )
        output = torch.empty(
            (*value.shape[:-1], fn.shape[0]), device=value.device, dtype=torch.float32
        )
        assert fn.is_contiguous() and value.shape[0] == 1
        r.pool.ops._check(
            ordered(
                value.data_ptr(),
                fn.data_ptr(),
                output.data_ptr(),
                value.shape[1],
                fn.shape[0],
                value.shape[-1],
                torch.cuda.current_stream().cuda_stream,
            )
        )
        return hc_split_sinkhorn(
            output * normalization,
            scale,
            base,
            block.hc_mult,
            block.hc_sinkhorn_iters,
            block.hc_eps,
        )
    if args.variant == "split_strict":
        value = x.flatten(2).float()
        normalization = torch.rsqrt(
            value.square().mean(-1, keepdim=True) + block.norm_eps
        )
        return strict_fn(
            F.linear(value, fn) * normalization,
            scale,
            base,
            block.hc_eps,
            block.hc_sinkhorn_iters,
        )
    function = compiled.hc_mixes if args.variant == "full" else strict_fn
    return function(
        x,
        fn,
        scale,
        base,
        block.norm_eps,
        block.hc_mult,
        block.hc_sinkhorn_iters,
        block.hc_eps,
    )


def select(enabled):
    for block in blocks:
        if "hc_mixes" in block.__dict__:
            delattr(block, "hc_mixes")
        if args.variant == "integrated" and not enabled:
            block.hc_mixes = MethodType(
                lambda block, x, fn, scale, base: source_hc_mixes(
                    x,
                    fn,
                    scale,
                    base,
                    block.norm_eps,
                    block.hc_mult,
                    block.hc_sinkhorn_iters,
                    block.hc_eps,
                ),
                block,
            )
        elif enabled and args.variant != "integrated":
            block.hc_mixes = MethodType(mixes, block)


records = []
try:
    with torch.inference_mode():
        for prompt in (
            "Count from one to twenty, separated by commas:",
            "The capital of France is",
        ):
            ids = torch.tensor(
                [r.tokenizer.encode(prompt, add_special_tokens=True)], device="cuda"
            )
            teacher = []

            def run(mode):
                r.reset()
                select(mode == "compiled_hc")
                before = r.pool.stats()["loads"]
                before_hc = 0 if r.hc_projection is None else r.hc_projection.calls
                logits, times, tokens = [], [], []
                value = ids
                for step in range(6):
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    output, score, _ = r.forward(value, r.position)
                    torch.cuda.synchronize()
                    times.append(time.monotonic() - started)
                    token = int(output.item())
                    tokens.append(token)
                    logits.append(score.cpu())
                    if len(teacher) == step:
                        teacher.append(token)
                    if teacher[step] == r.tokenizer.eos_token_id:
                        break
                    value = torch.tensor([[teacher[step]]], device="cuda")
                return dict(
                    mode=mode,
                    logits=torch.cat(logits),
                    argmax=tokens,
                    prefill_seconds=times[0],
                    prefill_tps=ids.shape[1] / times[0],
                    decode_step_seconds=times[1:],
                    decode_tps=(
                        (len(times) - 1) / sum(times[1:]) if len(times) > 1 else 0
                    ),
                    expert_loads=r.pool.stats()["loads"] - before,
                    runtime_hc_calls=(
                        0
                        if r.hc_projection is None
                        else r.hc_projection.calls - before_hc
                    ),
                )

            warmups = []
            for mode in ("reference", "compiled_hc"):
                result = run(mode)
                warmups.append({k: v for k, v in result.items() if k != "logits"})
            previous = {}
            runs = []
            for mode in ("reference", "compiled_hc", "compiled_hc", "reference"):
                result = run(mode)
                logits = result.pop("logits")
                if mode in previous:
                    assert torch.equal(logits, previous[mode]), mode + " replay drift"
                previous[mode] = logits
                assert result["expert_loads"] == 0, result
                runs.append(result)
                print(json.dumps(dict(progress=result)), flush=True)
            quality = distribution_metrics(
                previous["reference"], previous["compiled_hc"]
            )
            exact = torch.equal(previous["reference"], previous["compiled_hc"])
            if args.variant in ("ordered", "integrated") and not exact:
                print(
                    json.dumps(
                        dict(status="NUMERICAL_DRIFT", prompt=prompt, quality=quality)
                    ),
                    flush=True,
                )
                raise AssertionError("ordered projection did not preserve model logits")
            records.append(
                dict(
                    prompt=prompt,
                    input_tokens=ids.shape[1],
                    warmups=warmups,
                    runs=runs,
                    quality=quality,
                    source_logits_exact=exact,
                )
            )
        print(
            json.dumps(
                dict(
                    status="SCREEN_COMPLETE",
                    variant=args.variant,
                    positions_stop_at_reference_eos=True,
                    records=records,
                    source_identity=r.checkpoint.metadata["source_identity"],
                    scope="Two short teacher-forced prompts, compilation/warmup separated, exact repeats within each mode, warm zero-load target. Isolated instance HC patch; not production integration, MTP, adaptive or model quality acceptance.",
                ),
                indent=2,
            ),
            flush=True,
        )
finally:
    select(False)
    r.close()
