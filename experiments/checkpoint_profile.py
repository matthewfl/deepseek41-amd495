"""Bounded actual-model profiling; annotations carry module input geometry."""

from collections import defaultdict
import gzip
import json
from pathlib import Path

import torch


def export_profile(profile, stem):
    trace = Path(str(stem) + ".json")
    profile.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    groups = defaultdict(lambda: dict(count=0, gpu_us=0.0))
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
    for event in kernels:
        groups[event["name"]]["count"] += 1
        groups[event["name"]]["gpu_us"] += event["dur"]
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    union = 0.0
    end = float("-inf")
    for begin, stop in intervals:
        union += max(0, stop - max(begin, end))
        end = max(end, stop)
    with gzip.open(str(trace) + ".gz", "wt") as target:
        json.dump(dict(traceEvents=events), target)
    trace.unlink()
    return dict(
        trace=str(trace) + ".gz",
        kernel_count=len(kernels),
        summed_gpu_kernel_ms=sum(e["dur"] for e in kernels) / 1000,
        gpu_kernel_union_ms=union / 1000,
        kernel_groups=sorted(
            [dict(kernel=name, **v) for name, v in groups.items()],
            key=lambda r: r["gpu_us"],
            reverse=True,
        ),
        scope="Instrumented region; kernel sums can overlap. Gaps include host, IO and synchronization; not proof of one cause.",
    )


class ModuleLabels:
    def __init__(self, model):
        self.handles = []
        self.scopes = []
        for name, module in model.named_modules():
            if not name.startswith("layers.") or name.count(".") < 2:
                continue

            # Module hierarchy provides phase attribution, including projections.
            def before(module, inputs, name=name):
                shapes = [list(x.shape) for x in inputs if isinstance(x, torch.Tensor)]
                scope = torch.profiler.record_function(f"ds41.{name} shapes={shapes}")
                scope.__enter__()
                self.scopes.append(scope)

            def after(module, inputs, output):
                self.scopes.pop().__exit__(None, None, None)

            self.handles.extend(
                (
                    module.register_forward_pre_hook(before),
                    module.register_forward_hook(after, always_call=True),
                )
            )

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class PrefillProfiles:
    def __init__(self, runtime, layers, report_path, publish):
        self.runtime, self.layers = runtime, set(layers)
        self.report_path, self.publish = report_path, publish
        self.profile = self.labels = None
        self.handles = []
        for layer in runtime.model.layers:
            self.handles.extend(
                (
                    layer.register_forward_pre_hook(self.before),
                    layer.register_forward_hook(self.after),
                )
            )

    def before(self, layer, inputs):
        if layer.layer_id not in self.layers:
            return
        torch.cuda.synchronize()
        self.profile = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
        )
        self.profile.__enter__()
        self.labels = ModuleLabels(self.runtime.model)

    def after(self, layer, inputs, output):
        if layer.layer_id not in self.layers:
            return
        torch.cuda.synchronize()
        self.labels.close()
        self.labels = None
        self.profile.__exit__(None, None, None)
        stem = self.report_path.with_name(
            self.report_path.stem + f"-prefill-layer{layer.layer_id}-trace"
        )
        result = export_profile(self.profile, stem)
        result["layer"] = layer.layer_id
        self.profile = None
        self.publish(result)

    def close(self):
        if self.labels is not None:
            self.labels.close()
        if self.profile is not None:
            self.profile.__exit__(None, None, None)
        for handle in self.handles:
            handle.remove()
