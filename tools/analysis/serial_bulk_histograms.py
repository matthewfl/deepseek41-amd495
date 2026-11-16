#!/usr/bin/env python3
"""Analyze exact serial bulk occupancy. Logical payload streams are not DDR bytes."""
import argparse
import collections
import json
from pathlib import Path

THRESHOLDS = (65, 96, 128)
FORMATS = {1: "IQ1_S", 4: "native_FP4", 16: "IQ2_XXS_gate_up_Q2_K_down"}
BUCKETS = (("zero", 0, 0), ("1_15", 1, 15), ("16", 16, 16),
           ("17_64", 17, 64), ("65_127", 65, 127), ("128", 128, 128),
           ("129_256", 129, 256), ("257_plus", 257, 8192))


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate(data):
    if not isinstance(data, dict) or data.get("schema") != 1 or type(data.get("schema")) is not int or data.get("serial") is not True or data.get("diagnostic_only") is not True:
        raise ValueError("not a schema1 serial bulk diagnostic")
    tokens = integer(data.get("tokens"), 6, 8192, "tokens")
    experts = integer(data.get("experts"), 6, 4096, "experts")
    integer(data.get("routes"), 6, 6, "routes")
    counts, formats = data.get("expert_counts"), data.get("formats")
    if not isinstance(counts, list) or not isinstance(formats, list) or len(counts) != experts or len(formats) != experts:
        raise ValueError("invalid count/format extents")
    for n, f in zip(counts, formats):
        integer(n, 0, tokens, "expert count")
        if type(f) is not int or f not in FORMATS:
            raise ValueError("unsupported observed format")
    if sum(counts) != tokens * 6:
        raise ValueError("route total differs from layer tokens*6")
    integer(data.get("total_routes"), tokens * 6, tokens * 6, "total routes")
    for fmt, key in ((1, "iq1_routes"), (4, "native_routes"), (16, "iq2_routes")):
        exact = sum(n for n, f in zip(counts, formats) if f == fmt)
        integer(data.get(key), exact, exact, key)
    for key, lo, hi in (("layer", 0, 39), ("request_hash", 1, 2**64 - 1),
                        ("quantum_position", 0, 524288), ("first_position", 0, 524288),
                        ("epoch", 0, 2**64 - 1)):
        integer(data.get(key), lo, hi, key)
    if type(data.get("threshold")) is not int or data["threshold"] not in (64, 65, 96, 128):
        raise ValueError("invalid captured threshold")
    return list(zip(counts, formats))


def payload_bytes(dim, inter, fmt):
    """Exact encoded matrices, excluding allocator rounding/owners/codebooks.

    ggml-common.h: IQ1_S50B/256, IQ2_XXS66B/256, Q2_K84B/256.
    Native:4bit values plus one exponent byte/32 values per projection.
    """
    if type(dim) is not int or type(inter) is not int or dim < 256 or inter < 256 or dim % 256 or inter % 256:
        raise ValueError("dim/inter must be positive multiples of256")
    elements = dim * inter
    if fmt == 1:
        gate_up, down = 2 * (elements // 256) * 50, (elements // 256) * 50
    elif fmt == 16:
        gate_up, down = 2 * (elements // 256) * 66, (elements // 256) * 84
    elif fmt == 4:
        gate_up, down = 2 * (elements // 2 + elements // 32), elements // 2 + elements // 32
    else:
        raise ValueError("unsupported payload format")
    return {"gate_up": gate_up, "down": down, "total": gate_up + down}


def distribution(counts):
    useful = sum(counts)
    # Both single and fused GU kernels skip jact[j]==false before B loads/MMA.
    # BN64/128 are multiples of16: sum of per-tile ceil16 is ceil16(n_e).
    math_columns = sum((n + 15) // 16 * 16 for n in counts)
    active = [n for n in counts if n]
    return {
        "expert_observations": len(counts), "active_expert_observations": len(active),
        "useful_route_columns": useful, "wmma_fragment_columns": math_columns,
        "wmma_extra_columns": math_columns - useful,
        "wmma_column_math_utilization": useful / math_columns if math_columns else None,
        "max_routes_per_expert": max(counts, default=0),
        "count_histogram": {str(n): k for n, k in sorted(collections.Counter(counts).items())},
        "buckets": {name: {"experts": sum(lo <= n <= hi for n in counts),
                             "routes": sum(n for n in counts if lo <= n <= hi)}
                    for name, lo, hi in BUCKETS},
    }


def tile_policy(counts, threshold, payload):
    if threshold not in THRESHOLDS:
        raise ValueError("unsupported threshold")
    big = sum((n + 127) // 128 for n in counts if n >= threshold)
    small = sum((n + 63) // 64 for n in counts if 0 < n < threshold)
    active = sum(n > 0 for n in counts)
    useful = sum(counts)
    stages = big * 128 + small * 64
    tails = collections.Counter((n - 1) % (128 if n >= threshold else 64) + 1 for n in counts if n)
    return {
        "big_descriptors": big, "small_descriptors": small, "weight_stream_passes": big + small,
        "bn_staging_columns": stages, "bn_staging_extra_columns": stages - useful,
        "bn_staging_column_utilization": useful / stages if stages else None,
        "last_descriptor_valid_columns_histogram": {str(n): k for n, k in sorted(tails.items())},
        "unique_selected_expert_payload_bytes": {k: active * v for k, v in payload.items()},
        "logical_payload_stream_lower_bound_bytes": {k: (big + small) * v for k, v in payload.items()},
        "bucket_streams": {name: {
            "useful_route_columns": sum(n for n in counts if lo <= n <= hi),
            "wmma_fragment_columns": sum((n + 15) // 16 * 16 for n in counts if lo <= n <= hi),
            "weight_stream_passes": sum((n + (128 if n >= threshold else 64) - 1) //
                                        (128 if n >= threshold else 64) for n in counts if lo <= n <= hi),
            "logical_payload_stream_lower_bound_bytes": payload["total"] * sum(
                (n + (128 if n >= threshold else 64) - 1) // (128 if n >= threshold else 64)
                for n in counts if lo <= n <= hi)} for name, lo, hi in BUCKETS},
        "stream_passes_per_active_expert": (big + small) / active if active else None,
        "logical_payload_stream_bytes_per_useful_route": (big + small) * payload["total"] / useful if useful else None,
    }


def analyze_pairs(pairs, dim, inter):
    result = {"all": distribution([n for n, _ in pairs]), "formats": {}}
    for fmt, name in FORMATS.items():
        counts = [n for n, f in pairs if f == fmt]
        payload = payload_bytes(dim, inter, fmt)
        result["formats"][str(fmt)] = {
            "name": name, **distribution(counts), "encoded_expert_payload_bytes": payload,
            "thresholds": {str(t): tile_policy(counts, t, payload) for t in THRESHOLDS}}
    result["thresholds"] = {}
    for t in THRESHOLDS:
        groups = [r["thresholds"][str(t)] for r in result["formats"].values()]
        result["thresholds"][str(t)] = {
            **{k: sum(g[k] for g in groups) for k in ("big_descriptors", "small_descriptors", "weight_stream_passes", "bn_staging_columns")},
            "logical_payload_stream_lower_bound_bytes": {k: sum(g["logical_payload_stream_lower_bound_bytes"][k] for g in groups) for k in ("gate_up", "down", "total")}}
    return result


def analyze(records, dim=5120, inter=2304):
    output, combined, seen = [], [], set()
    for source, data in records:
        pairs = validate(data)
        key = (data["request_hash"], data["quantum_position"], data["layer"])
        if key in seen:
            raise ValueError("duplicate request/quantum/layer capture")
        seen.add(key)
        combined.extend(pairs)
        output.append({"source": str(source), "captured_threshold": data["threshold"], **{k: data[k] for k in
                       ("request_hash", "quantum_position", "first_position", "layer", "epoch", "tokens", "experts")},
                       **analyze_pairs(pairs, dim, inter)})
    return {"schema": 1, "dim": dim, "intermediate": inter, "records": output,
            "aggregate": {"records": len(output), "layer_tokens": sum(r["tokens"] for r in output), **analyze_pairs(combined, dim, inter)},
            "scope": [
                "Exact captured invocation counts/formats. Each layer uses its own tokens; causal-cone clipping is valid.",
                "WMMA column math utilization is useful columns/ceil16 columns, not GPU occupancy, active waves or achieved FLOPS.",
                "Whole16-column tails skip B fragment loads and MMA; BN staging padding is a separate quantity.",
                "Logical payload streams count full encoded matrices once per valid N descriptor; not physical DDR traffic or measured cache misses.",
                "Unique payload totals are sums of per-invocation selected expert payloads, not globally unique resident bytes.",
                "Payload excludes allocator/page rounding, owner metadata, activations, lookup codebooks, scales reread within decoders and padded input staging.",
                "Format guards reject other-codec descriptors before weight decode. Counts do not reconstruct real token co-occurrence or hidden values."],
            "source_basis": ["mmb.cu:mmb_tile_gemm jact and guarded B/MMA loops", "mmb.cu:mmb_tile_gemm_glu jact and guarded B/MMA loops", "mmb-ds41-bulk.cuh:threshold-selected BN64/128 descriptors and format guards", "ggml-common.h:block_iq1_s,block_iq2_xxs,block_q2_K"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--dim", type=int, default=5120)
    p.add_argument("--intermediate", type=int, default=2304)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    files = sorted({f for x in args.inputs for f in (x.glob("serial-layer*.json") if x.is_dir() else [x])})
    if not files:
        p.error("no serial histogram files")
    if len(files) > 40:
        p.error("at most40 captured layer records per analysis")
    records = []
    for f in files:
        with f.open("rb") as source:
            encoded = source.read(65537)
        if len(encoded) > 65536:
            p.error(f"capture exceeds64KiB: {f}")
        records.append((f, json.loads(encoded)))
    result = json.dumps(analyze(records, args.dim, args.intermediate), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
