#!/usr/bin/env python3
"""Correlate HIP dispatches to ROCTX host ranges, then summarize device work."""
import argparse, bisect, collections, csv, hashlib, json, math, re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()


def rows(suffix):
    files = list(a.directory.rglob("*" + suffix + ".csv"))
    assert len(files) == 1, (suffix, files)
    with files[0].open() as f:
        return list(csv.DictReader(f))


def span(r):
    return int(r["Start_Timestamp"]), int(r["End_Timestamp"])


markers = rows("marker_api_trace")
apis = rows("hip_api_trace")
kernels = rows("kernel_trace")
copies = rows("memory_copy_trace")
prefill = [r for r in markers if r["Function"].startswith("ds4.prefill ")]
assert len(prefill) == 1
lo, hi = span(prefill[0])
tid = prefill[0]["Thread_Id"]
scopes = []
counter = collections.Counter()
for r in sorted(markers, key=lambda x: span(x)[0]):
    if not r["Function"].startswith("ds4.layer_range "):
        continue
    meta = {
        k: (int(v) if v.isdigit() else v)
        for k, v in re.findall(r"(\w+)=([^ ]+)", r["Function"])
    }
    layer = meta["layer_begin"]
    ordinal = counter[layer]
    counter[layer] += 1
    scopes.append(
        dict(
            start=span(r)[0],
            end=span(r)[1],
            thread=r["Thread_Id"],
            layer=layer,
            tokens=meta["tokens"],
            band_ordinal=ordinal,
            name=r["Function"],
        )
    )
starts = [r["start"] for r in scopes]


def scope_for(r):
    t = span(r)[0]
    if not lo <= t <= hi:
        return None
    i = bisect.bisect_right(starts, t) - 1
    if i >= 0 and t <= scopes[i]["end"] and r.get("Thread_Id") == scopes[i]["thread"]:
        return i
    return -1


api_map = {r["Correlation_Id"]: r for r in apis}
scoped = []
missing = 0
for r in kernels:
    api = api_map.get(r["Correlation_Id"])
    if api is None:
        missing += 1
        continue
    i = scope_for(api)
    if i is not None:
        scoped.append((r, i))


def family(name):
    if "mul_mat_q<" in name:
        m = re.search(r"ggml_type\)(\d+)", name)
        return "MMQ type" + (m.group(1) if m else "?")
    if "mmb_routed_kernel" in name:
        return "MMB routed Q2_K"  # WTYPE42 in captured trace, checked source
    if "mmb_routed_glu" in name:
        return "MMB routed GLU"
    if "flash_attn" in name:
        return "Attention flash"
    if "indexer" in name or "topk_block_radix" in name or "topk_merge" in name:
        return "Attention index/topk"
    if "mmb_q8f16" in name:
        return "MMB Q8 dense"
    if "Cijk_" in name:
        return "Vendor GEMM"
    if "quantize" in name:
        return "Activation quantization"
    if "mm_ids" in name or "mmb_build_desc" in name:
        return "Route sort/task metadata"
    if "swiglu" in name or "glu_" in name:
        return "GLU"
    if "combine" in name:
        return "Combine"
    if "hc_" in name or "rms_norm_mix" in name:
        return "HC/normalization"
    if "copyBuffer" in name:
        return "Device copy kernel"
    if "fillBuffer" in name:
        return "Device fill kernel"
    return "Other"


def percent(v, q):
    return sorted(v)[min(len(v) - 1, math.ceil(q * len(v)) - 1)] if v else 0


def summarize(group):
    ds = [(span(r)[1] - span(r)[0]) / 1e6 for r in group]
    dims = collections.Counter(
        tuple(
            r[k]
            for k in [
                "Workgroup_Size_X",
                "Workgroup_Size_Y",
                "Workgroup_Size_Z",
                "Grid_Size_X",
                "Grid_Size_Y",
                "Grid_Size_Z",
            ]
        )
        for r in group
    )
    return {
        "count": len(ds),
        "sum_ms": sum(ds),
        "p50_ms": percent(ds, 0.5),
        "p95_ms": percent(ds, 0.95),
        "max_ms": max(ds, default=0),
        "launch_dimensions_top": [
            {"wg_grid": d, "count": c} for d, c in dims.most_common(4)
        ],
    }


def groups_summary(pairs, key):
    d = collections.defaultdict(list)
    for r, i in pairs:
        d[key(r, i)].append(r)
    return sorted(
        [dict(key=k, **summarize(v)) for k, v in d.items()],
        key=lambda x: x["sum_ms"],
        reverse=True,
    )


def interval_union(intervals):
    end = None
    total = 0
    gaps = []
    for s, e in sorted(intervals):
        if end is None:
            total += e - s
            end = e
        elif s > end:
            gaps.append((s - end, s, end))
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total, gaps


intervals = [span(r) for r, i in scoped]
busy, gaps = interval_union(intervals)
scoped_copies = []
for r in copies:
    api = api_map.get(r["Correlation_Id"])
    if api is not None and scope_for(api) is not None:
        scoped_copies.append(r)
combined_busy, _ = interval_union(intervals + [span(r) for r in scoped_copies])
per_scope = []
for i, s in enumerate(scopes):
    rs = [r for r, j in scoped if i == j]
    b, g = interval_union([span(r) for r in rs])
    per_scope.append(
        dict(
            **s,
            host_ms=(s["end"] - s["start"]) / 1e6,
            kernel_busy_ms=b / 1e6,
            kernel_sum_ms=sum(span(r)[1] - span(r)[0] for r in rs) / 1e6,
            kernel_count=len(rs),
            families=[
                {k: v for k, v in f.items() if k != "launch_dimensions_top"}
                for f in groups_summary(
                    [(r, i) for r in rs], lambda r, i: family(r["Kernel_Name"])
                )
            ]
        )
    )
hip_in = [r for r in apis if scope_for(r) is not None]
hip_groups = collections.defaultdict(list)
for r in hip_in:
    hip_groups[r["Function"]].append((span(r)[1] - span(r)[0]) / 1e6)
report = {
    "scope": "Diagnostic only; launch-to-range attribution uses HIP correlation and host API timestamp/thread, never GPU timestamp containment. Kernel sums can overlap; uncovered GPU intervals do not prove CPU launch starvation. Tail query token counts are from actual ROCTX, not assumed full prompt.",
    "prefill_host_ms": (hi - lo) / 1e6,
    "kernel_count": len(scoped),
    "all_kernel_count": len(kernels),
    "missing_hip_correlation_all": missing,
    "prefill_unscoped_kernel_count": sum(i < 0 for r, i in scoped),
    "kernel_busy_union_ms": busy / 1e6,
    "kernel_sum_ms": sum(span(r)[1] - span(r)[0] for r, i in scoped) / 1e6,
    "kernel_plus_copy_busy_union_ms": combined_busy / 1e6,
    "copy_count": len(scoped_copies),
    "copy_duration_sum_ms": sum(span(r)[1] - span(r)[0] for r in scoped_copies) / 1e6,
    "kernel_internal_gaps_ms": sum(x[0] for x in gaps) / 1e6,
    "largest_kernel_gaps": [
        {"duration_ms": x[0] / 1e6, "relative_end_ms": (x[1] - lo) / 1e6}
        for x in sorted(gaps, reverse=True)[:20]
    ],
    "families": groups_summary(scoped, lambda r, i: family(r["Kernel_Name"])),
    "kernels": groups_summary(scoped, lambda r, i: r["Kernel_Name"]),
    "layers": groups_summary(
        scoped, lambda r, i: str(scopes[i]["layer"]) if i >= 0 else "unscoped"
    ),
    "layer_bands": per_scope,
    "hip_api": [
        {
            "function": k,
            "count": len(v),
            "sum_ms": sum(v),
            "p95_ms": percent(v, 0.95),
            "max_ms": max(v),
        }
        for k, v in sorted(hip_groups.items(), key=lambda kv: sum(kv[1]), reverse=True)
    ],
    "inputs": [
        {
            "path": str(f),
            "bytes": f.stat().st_size,
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        }
        for f in sorted(a.directory.rglob("*.csv"))
    ],
}
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        {
            k: report[k]
            for k in [
                "prefill_host_ms",
                "kernel_count",
                "missing_hip_correlation_all",
                "prefill_unscoped_kernel_count",
                "kernel_busy_union_ms",
                "kernel_sum_ms",
                "kernel_plus_copy_busy_union_ms",
                "kernel_internal_gaps_ms",
            ]
        },
        indent=2,
    )
)
print(json.dumps(report["families"], indent=2))
