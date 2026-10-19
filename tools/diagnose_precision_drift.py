"""Teacher-forced layer/routing/distribution trace for one compact expert.

Captures bounded CPU tensors, loads the model once, and does not time inference.
"""

import argparse
import json
from pathlib import Path
import tempfile
import time
import torch
from ds41_artifacts import SidecarStore
from ds41_expert_versions import ExpertVersion
from ds41_model import TargetRuntime
from ds41_quantization_service import QuantizationService
from ds41_quality import distribution_metrics, tensor_metrics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--prompt", default="The capital of France is")
a = p.parse_args()
runtime = service = None
hooks = []
label = "native"
hidden, routes, local = {}, {}, {}


class ObservedLease:
    def __init__(self, lease, reference):
        self.lease, self.reference = lease, reference

    def execute(self, x, routing):
        output = self.lease.execute(x, routing)
        if label == "native" and self.reference.key[1] == 0:
            local[self.reference.key] = (
                x.detach().cpu(),
                routing.detach().cpu(),
                output.detach().cpu(),
            )
        return output

    def close(self):
        self.lease.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        runtime = TargetRuntime(
            a.catalog,
            max_context=128,
            expert_budget=32 << 30,
            sidecars=SidecarStore(root),
        )
        ids = torch.tensor(
            [runtime.tokenizer.encode(a.prompt, add_special_tokens=True)], device="cuda"
        )
        if ids.shape[1] > 64:
            raise ValueError("diagnostic capture prompt limited to 64 tokens")
        deadline = time.monotonic() + 600
        original = runtime.pool.acquire_version

        def observed(reference, **kwargs):
            return ObservedLease(original(reference, **kwargs), reference)

        runtime.pool.acquire_version = observed
        for layer in runtime.model.layers:

            def capture(module, args, output, index=layer.layer_id):
                hidden[(label, index)] = (
                    output[0].detach().cpu(),
                    output[1].detach().cpu(),
                )

            def routing(module, args, output, index=layer.layer_id):
                routes[(label, index)] = (
                    output[0].detach().cpu(),
                    output[1].detach().cpu(),
                )

            hooks.append(layer.register_forward_hook(capture))
            hooks.append(layer.ffn.gate.register_forward_hook(routing))
        native_view = runtime.precision_manifest.snapshot()
        token, logits, _ = runtime.forward(ids, precision_snapshot=native_view)
        ref_logits = logits.cpu()
        selected = min(local)
        service = QuantizationService(runtime.checkpoint, root)
        artifact = service.request(selected).result(30)
        compact = ExpertVersion(selected, artifact.key, artifact.record_id)
        job = runtime.precision_transitions.stage(compact)
        while not job.future.done():
            assert time.monotonic() < deadline
            time.sleep(0.002)
        label = "compact"
        runtime.reset()
        compact_token, compact_logits, _ = runtime.forward(ids)
        label = "replay"
        runtime.reset()
        _, replay_logits, _ = runtime.forward(ids, precision_snapshot=native_view)
        assert torch.equal(ref_logits, replay_logits.cpu())
        trace = []
        for layer in range(len(runtime.model.layers)):
            reference, pre = hidden[("native", layer)]
            candidate, candidate_pre = hidden[("compact", layer)]
            replay, _ = hidden[("replay", layer)]
            assert torch.equal(reference, replay), layer
            weights, indices = routes[("native", layer)]
            candidate_weights, candidate_indices = routes[("compact", layer)]
            # Ignore top-k ordering when counting routing set changes.
            overlap = (indices[:, :, None] == candidate_indices[:, None, :]).any(-1)
            trace.append(
                dict(
                    layer=layer,
                    hidden=tensor_metrics(reference, candidate),
                    last_token_hidden=tensor_metrics(
                        reference[:, -1], candidate[:, -1]
                    ),
                    next_pre_mix=tensor_metrics(pre, candidate_pre),
                    selected_expert_overlap=float(overlap.float().mean()),
                    tokens_with_different_expert_sets=int((~overlap.all(-1)).sum()),
                )
            )
        label = "local"
        x, weight, reference = local[selected]
        with runtime.pool.acquire_version(compact) as lease:
            candidate = lease.execute(x.cuda(), weight.cuda()).cpu()
        print(
            json.dumps(
                dict(
                    status="PASS",
                    source_identity=runtime.checkpoint.metadata["source_identity"],
                    prompt=a.prompt,
                    prompt_tokens=ids.shape[1],
                    changed_expert=selected,
                    native_token=int(token.item()),
                    compact_token=int(compact_token.item()),
                    actual_expert_input_rows=x.shape[0],
                    actual_routing_weights=weight.flatten().tolist(),
                    local_expert_output=tensor_metrics(reference, candidate),
                    logits=distribution_metrics(ref_logits, compact_logits.cpu()),
                    layers=trace,
                    native_replay_all_layers_exact=True,
                    scope="Single teacher-forced prompt numerical diagnosis; PASS verifies tracing and native replay, NOT quantization quality or TPS acceptance",
                ),
                indent=2,
            )
        )
finally:
    for hook in hooks:
        hook.remove()
    if service is not None:
        service.close()
    if runtime is not None:
        runtime.close()
