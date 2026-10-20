"""Attribute GPU kernels through launch correlation to labeled CPU modules.

Usage: python experiments/summarize_checkpoint_trace.py TRACE.json.gz OUTPUT.json
Kernel times are exclusive by launch; CPU module spans are nested and not summed.
"""

import bisect
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import statistics
import sys


def summarize(events):
    cpu = {}
    launches = {}
    runtime_api = defaultdict(list)
    labels = defaultdict(list)
    kernels = []
    for e in events:
        if e.get("ph") != "X":
            continue
        args = e.get("args", {})
        if e.get("cat") == "cpu_op":
            cpu[args.get("External id")] = e
        elif e.get("cat") == "cuda_runtime":
            launches[args.get("correlation")] = e
            runtime_api[e["name"]].append(e["dur"])
        elif e.get("cat") == "user_annotation" and e["name"].startswith("ds41."):
            labels[e["tid"]].append(e)
        elif e.get("cat") == "kernel":
            kernels.append(e)
    # Assign each launch to its deepest enclosing module scope on the CPU thread.
    scope_for = {}
    for tid, regions in labels.items():
        regions.sort(key=lambda e: (e["ts"], -e["dur"]))
        ordered = sorted(
            (e for e in launches.values() if e["tid"] == tid), key=lambda e: e["ts"]
        )
        stack = []
        i = 0
        for launch in ordered:
            t = launch["ts"]
            while i < len(regions) and regions[i]["ts"] <= t:
                r = regions[i]
                while stack and stack[-1]["ts"] + stack[-1]["dur"] <= r["ts"]:
                    stack.pop()
                stack.append(r)
                i += 1
            while stack and stack[-1]["ts"] + stack[-1]["dur"] <= t:
                stack.pop()
            if stack:
                scope_for[launch["args"].get("correlation")] = stack[-1]["name"]
    categories = defaultdict(lambda: dict(count=0, gpu_ms=0.0))
    modules = defaultdict(lambda: dict(count=0, gpu_ms=0.0, example_shapes=[]))
    groups = {}
    unmatched = 0
    intervals = []
    for kernel in kernels:
        args = kernel.get("args", {})
        corr = args.get("correlation")
        launch = launches.get(corr)
        scope = scope_for.get(corr, "unlabeled")
        parts = scope.split(" shapes=")[0].split(".")
        if "indexer" in parts:
            category = "indexer (inside attention)"
        elif "attn" in parts:
            category = "attention excluding indexer"
        elif "ffn" in parts:
            category = "FFN"
        elif "engram" in parts:
            category = "Engram"
        else:
            category = "other/unlabeled"
        categories[category]["count"] += 1
        categories[category]["gpu_ms"] += kernel["dur"] / 1000
        module_name = re.sub(r"^ds41\.layers\.\d+\.?", "", scope.split(" shapes=")[0])
        module = modules[module_name]
        module["count"] += 1
        module["gpu_ms"] += kernel["dur"] / 1000
        geometry = scope.split(" shapes=", 1)[-1] if " shapes=" in scope else None
        if (
            geometry
            and geometry not in module["example_shapes"]
            and len(module["example_shapes"]) < 4
        ):
            module["example_shapes"].append(geometry)
        op = cpu.get(args.get("External id"))
        if op is None and launch is not None:
            op = cpu.get(launch.get("args", {}).get("External id"))
        if launch is None:
            unmatched += 1
        key = (category, kernel["name"])
        if key not in groups:
            groups[key] = dict(
                category=category,
                kernel=kernel["name"],
                count=0,
                gpu_ms=0.0,
                input_shapes=[],
                module_examples=[],
            )
        group = groups[key]
        group["count"] += 1
        group["gpu_ms"] += kernel["dur"] / 1000
        shape = op.get("args", {}).get("Input Dims") if op else None
        if (
            shape
            and shape not in group["input_shapes"]
            and len(group["input_shapes"]) < 8
        ):
            group["input_shapes"].append(shape)
        if scope not in group["module_examples"] and len(group["module_examples"]) < 4:
            group["module_examples"].append(scope)
        intervals.append((kernel["ts"], kernel["ts"] + kernel["dur"]))
    intervals.sort()
    union, end = 0.0, float("-inf")
    for begin, stop in intervals:
        union += max(0, stop - max(begin, end))
        end = max(end, stop)
    span = intervals[-1][1] - intervals[0][0] if intervals else 0
    return dict(
        kernel_count=len(kernels),
        unmatched_launches=unmatched,
        summed_kernel_ms=sum(e["dur"] for e in kernels) / 1000,
        kernel_union_ms=union / 1000,
        first_to_last_kernel_span_ms=span / 1000,
        uncovered_between_first_last_ms=(span - union) / 1000,
        categories=dict(categories),
        modules=dict(modules),
        runtime_api={
            name: dict(
                count=len(values),
                summed_cpu_ms=sum(values) / 1000,
                median_cpu_us=statistics.median(values),
            )
            for name, values in runtime_api.items()
        },
        kernel_groups=sorted(groups.values(), key=lambda e: e["gpu_ms"], reverse=True),
        method="HIP correlation maps kernel to CPU launch; deepest labeled module containing launch determines phase. CPU-op external IDs supply shapes when available; otherwise module label supplies input geometry. Uncovered time is not attributed to a specific cause.",
    )


if __name__ == "__main__":
    with gzip.open(sys.argv[1], "rt") as source:
        result = summarize(json.load(source)["traceEvents"])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in result.items() if k != "kernel_groups"}, indent=2)
    )
