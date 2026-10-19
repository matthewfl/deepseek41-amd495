"""Compare FP8 projections on identical real inputs; always execute native outputs."""

import argparse
import json
import math
from pathlib import Path
import torch
from ds41_checkpoint import NativeLinear
from ds41_model import TargetRuntime
from ds41_vendor import DenseVendorCache
from ds41_codec import TextCodec

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--source", required=True)
p.add_argument("--replay", action="store_true")
p.add_argument("--control-layer", type=int, choices=range(40))
p.add_argument("--control-case", type=Path)
a = p.parse_args()
if a.control_layer is not None and not a.replay:
    p.error("control tracing requires --replay")
if a.control_case is not None and a.control_layer is None:
    p.error("control case requires --control-layer")
r = TargetRuntime(a.catalog, max_context=128, expert_budget=96 << 30)
cache = DenseVendorCache(12 << 30, grouped=True)
original = NativeLinear.forward
rows = []
names = {id(module): name for name, module in r.model.named_modules()}
baseline_blocks = {}
block_checks = []
phase = "single_probe"
hooks = []
control_baseline, control_counts, control_checks, restore_methods = {}, {}, [], []


def block_hook(layer):
    def observe(module, inputs, output):
        values = output if isinstance(output, tuple) else (output,)
        for slot, tensor in enumerate(values):
            if not isinstance(tensor, torch.Tensor):
                continue
            value = tensor.detach().cpu()
            key = (layer, slot)
            if phase == "native_baseline":
                baseline_blocks[key] = value
                assert (
                    sum(v.numel() * v.element_size() for v in baseline_blocks.values())
                    <= 256 << 20
                )
            elif a.replay:
                reference = baseline_blocks[key]
                error = value.float() - reference.float()
                block_checks.append(
                    dict(
                        phase=phase,
                        layer=layer,
                        slot=slot,
                        different=int((value != reference).sum()),
                        elements=value.numel(),
                        max_abs_error=float(error.abs().max()),
                    )
                )

    return observe


def observe_control(name, tensors):
    for slot, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            continue
        key = f"{name}:{slot}"
        value = tensor.detach().cpu()
        if phase == "native_baseline":
            control_baseline[key] = value
            charge = sum(
                v.numel() * v.element_size()
                for v in (*baseline_blocks.values(), *control_baseline.values())
            )
            assert charge <= 256 << 20, "diagnostic snapshot budget exceeded"
        else:
            reference = control_baseline[key]
            delta = value.float() - reference.float()
            control_checks.append(
                dict(
                    phase=phase,
                    node=key,
                    shape=list(value.shape),
                    different=int((value != reference).sum()),
                    max_abs_error=float(delta.abs().max()),
                )
            )


def trace_control(name, function):
    def wrapped(*args, **kwargs):
        count = control_counts.get(name, 0)
        control_counts[name] = count + 1
        observe_control(f"{name}:{count}:input", args)
        result = function(*args, **kwargs)
        observe_control(
            f"{name}:{count}:output", result if isinstance(result, tuple) else (result,)
        )
        return result

    return wrapped


def control_module_hook(name):
    def observe(module, inputs, output):
        count = control_counts.get(name, 0)
        control_counts[name] = count + 1
        observe_control(f"{name}:{count}:input", inputs)
        observe_control(
            f"{name}:{count}:output", output if isinstance(output, tuple) else (output,)
        )

    return observe


def compare(module, x):
    reference = original(module, x)
    if module.bits != 8 or math.prod(x.shape[:-1]) < 32:
        return reference
    candidate = cache.linear(module, x)
    if candidate is None:
        rows.append(dict(module=names.get(id(module)), fallback=True))
        return reference
    error = candidate.float() - reference.float()
    different = int((candidate != reference).sum().item())
    rows.append(
        dict(
            module=names.get(id(module)),
            fallback=False,
            input_shape=list(x.shape),
            output_shape=list(reference.shape),
            different=different,
            elements=reference.numel(),
            finite=bool(torch.isfinite(candidate).all()),
            max_abs_error=float(error.abs().max()),
            nmse=float(
                error.square().sum() / reference.float().square().sum().clamp_min(1e-30)
            ),
        )
    )
    return reference


try:
    codec = TextCodec(a.source, max_context=128)
    question = (
        "Write a Python function that returns the larger of two integers."
        " This is for a careful introductory programming lesson. "
        "Keep the output readable, use conventional formatting, and avoid "
        "unnecessary commentary. The examples should be straightforward "
        "enough for a beginner to follow and check by hand."
    )
    ids = torch.tensor(
        [
            r.tokenizer.encode(
                codec.chat_prompt([dict(role="user", content=question)]),
                add_special_tokens=True,
            )
        ],
        device="cuda",
    )
    assert ids.shape[1] >= 32
    phases = (
        ("native_baseline", "probe_native_output", "native_repeat")
        if a.replay
        else ("single_probe",)
    )
    if a.replay:
        hooks = [
            block.register_forward_hook(block_hook(i))
            for i, block in enumerate(r.model.layers)
        ]
    if a.control_layer is not None:
        block = r.model.layers[a.control_layer]
        for name in ("hc_mixes", "hc_pre", "hc_post"):
            function = getattr(block, name)
            restore_methods.append((block, name, function))
            setattr(block, name, trace_control(name, function))
        for name in ("attn_norm", "attn", "ffn_norm", "ffn"):
            hooks.append(
                getattr(block, name).register_forward_hook(control_module_hook(name))
            )
        gate = block.ffn.gate
        control_baseline["gate_weight"] = gate.weight.detach().cpu()
        control_baseline["gate_bias"] = gate.bias.detach().cpu()
        gate_config = {
            name: getattr(gate, name)
            for name in (
                "topk",
                "score_func",
                "gate_temp",
                "norm_topk_prob",
                "route_scale",
            )
        }
        hooks.append(gate.register_forward_hook(control_module_hook("gate")))
        hooks.append(
            block.ffn.shared_experts.register_forward_hook(
                control_module_hook("shared_experts")
            )
        )
    replay_outputs = []
    reference_logits = None
    for phase in phases:
        control_counts.clear()
        r.reset()
        NativeLinear.forward = (
            compare if phase in ("single_probe", "probe_native_output") else original
        )
        token, logits, _ = r.forward(ids)
        torch.cuda.synchronize()
        assert torch.isfinite(logits).all()
        value = logits.cpu()
        if reference_logits is None:
            reference_logits = value
        replay_outputs.append(
            dict(
                phase=phase,
                token=int(token.item()),
                logits_exact=bool(torch.equal(value, reference_logits)),
                logit_nmse=float(
                    (value - reference_logits).square().sum()
                    / reference_logits.square().sum().clamp_min(1e-30)
                ),
            )
        )
    if a.control_case is not None:
        a.control_case.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                source_identity=r.checkpoint.metadata["source_identity"],
                layer=a.control_layer,
                tensors=control_baseline,
                gate_config=gate_config,
                torch_version=str(torch.__version__),
                scope="Actual native-baseline control inputs/outputs; diagnostic CPU snapshot",
            ),
            a.control_case,
        )
    print(
        json.dumps(
            dict(
                status="COMPLETE",
                source_identity=r.checkpoint.metadata["source_identity"],
                prompt_tokens=ids.shape[1],
                first_token=int(token.item()),
                comparisons=rows,
                block_replay=block_checks,
                control_replay=control_checks,
                control_layer=a.control_layer,
                replay_outputs=replay_outputs,
                cache=cache.stats(),
                scope="Native output is always returned; grouped dots compared on identical real per-node inputs; synchronization and doubled work invalidate TPS, not a quality or replay pass",
            ),
            indent=2,
        )
    )
finally:
    for block, name, function in restore_methods:
        setattr(block, name, function)
    for hook in hooks:
        hook.remove()
    NativeLinear.forward = original
    cache.close()
    r.close()
