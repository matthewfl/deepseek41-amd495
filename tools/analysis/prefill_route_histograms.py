#!/usr/bin/env python3
"""Validate bounded diagnostic route histograms; no GPU/runtime dependencies."""
import argparse
import hashlib
import json
from pathlib import Path

BANDS = (65536, 126976, 129024)
THRESHOLDS = (64, 65, 96, 128)
BUCKETS = (("zero", 0, 0), ("1_16", 1, 16), ("17_32", 17, 32),
           ("33_64", 33, 64), ("65_128", 65, 128), ("129_256", 129, 256),
           ("257_512", 257, 512), ("513_1024", 513, 1024), ("above_1024", 1025, 98304))


def integer(obj, key, low, high):
    if not isinstance(obj, dict):
        raise ValueError("metadata entry is not an object")
    value = obj.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {key}: {value!r}")
    return value


def distribution(pairs, threshold):
    counts = [n for n, _ in pairs]
    routes = sum(counts)
    padded16 = sum((n + 15) // 16 * 16 for n in counts)
    staging = sum((n + (128 if n >= threshold else 64) - 1) //
                  (128 if n >= threshold else 64) * (128 if n >= threshold else 64)
                  for n in counts)
    ordered = sorted(counts, reverse=True)
    return {
        "expert_observations": len(counts), "active_expert_observations": sum(n > 0 for n in counts),
        "routes": routes, "max_routes_per_expert": max(counts, default=0),
        "k16_padded_rows": padded16, "k16_extra_rows": padded16 - routes,
        "k16_padding_ratio": padded16 / routes if routes else None,
        "bn_staging_padded_rows": staging, "bn_staging_extra_rows": staging - routes,
        "bn_staging_padding_ratio": staging / routes if routes else None,
        "big_descriptors": sum((n + 127) // 128 for n in counts if n >= threshold),
        "small_descriptors": sum((n + 63) // 64 for n in counts if n < threshold),
        "buckets": {name: {"experts": sum(lo <= n <= hi for n in counts),
                              "routes": sum(n for n in counts if lo <= n <= hi)}
                    for name, lo, hi in BUCKETS},
        "top": {str(k): {"routes": sum(ordered[:k]),
                          "route_fraction": sum(ordered[:k]) / routes if routes else None}
                for k in (8, 48, 96)},
        "at_least": {str(k): {"experts": sum(n >= k for n in counts),
                               "routes": sum(n for n in counts if n >= k),
                               "route_fraction": sum(n for n in counts if n >= k) / routes if routes else None}
                     for k in (256, 512, 1024)},
    }


def validate(data):
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data.get("schema") != 1 or data.get("diagnostic_only") is not True:
        raise ValueError("not a schema1 diagnostic histogram")
    band = integer(data, "band_anchor", 0, 131072)
    if band not in BANDS:
        raise ValueError("unknown selected band")
    position = integer(data, "coordinator_position", band, band + 2047)
    layer = integer(data, "layer", 0, 39)
    integer(data, "epoch", 0, (1 << 64) - 1)
    tokens = integer(data, "tokens", 6, 8192)
    if integer(data, "routes", 6, 6) != 6:
        raise ValueError("routes must be six")
    experts = integer(data, "experts", 6, 4096)
    threshold = integer(data, "threshold", 1, 128)
    if threshold not in THRESHOLDS:
        raise ValueError("unsupported tile threshold")
    counts, formats = data.get("expert_counts"), data.get("formats")
    if not isinstance(counts, list) or len(counts) != experts or any(type(n) is not int or not 0 <= n <= tokens for n in counts):
        raise ValueError("invalid expert counts (each expert occurs at most once/token)")
    if not isinstance(formats, list) or len(formats) != experts or any(type(f) is not int or f not in (4, 16) for f in formats):
        raise ValueError("invalid formats")
    total = sum(counts)
    native = sum(n for n, f in zip(counts, formats) if f == 4)
    compact = total - native
    if total != tokens * 6 or integer(data, "total_routes", 0, 98304) != total:
        raise ValueError("total routes mismatch")
    if integer(data, "native_routes", 0, total) != native or integer(data, "compact_routes", 0, total) != compact:
        raise ValueError("format totals mismatch")
    if integer(data, "readback_bytes", 0, 1 << 20) != (experts + 1) * 4 + experts:
        raise ValueError("readback byte count mismatch")
    members = data.get("members")
    if not isinstance(members, list) or not 1 <= len(members) <= 4:
        raise ValueError("invalid members")
    slots, offset, positions = set(), 0, []
    for member in members:
        slot = integer(member, "slot", 0, 3)
        first = integer(member, "first_position", position, position + 2047)
        rows = integer(member, "rows", 6, 2048)
        if slot in slots or integer(member, "packed_offset", 0, tokens) != offset or first + rows > position + 2048:
            raise ValueError("invalid member slot/packed interval/chronological band")
        slots.add(slot)
        offset += rows
        positions.append(first)
    if offset != tokens:
        raise ValueError("member rows do not sum to packed tokens")
    pairs = list(zip(counts, formats))
    return {"band_anchor": band, "coordinator_position": position, "layer": layer,
            "epoch": data["epoch"], "tokens": tokens, "experts": experts, "threshold": threshold,
            "members": members, "member_positions_aligned": len(set(positions)) == 1,
            "all": distribution(pairs, threshold),
            "native": distribution([(n, f) for n, f in pairs if f == 4], threshold),
            "compact": distribution([(n, f) for n, f in pairs if f == 16], threshold)}


def aggregate(records):
    """Sum per-invocation top-k, not a fictitious global top-k expert ranking."""
    out = {"records": len(records), "tokens": sum(r["tokens"] for r in records)}
    for kind in ("all", "native", "compact"):
        d = [r[kind] for r in records]
        routes = sum(x["routes"] for x in d)
        value = {k: sum(x[k] for x in d) for k in
                 ("expert_observations", "active_expert_observations", "routes", "k16_padded_rows",
                  "k16_extra_rows", "bn_staging_padded_rows", "bn_staging_extra_rows", "big_descriptors", "small_descriptors")}
        value["k16_padding_ratio"] = value["k16_padded_rows"] / routes if routes else None
        value["bn_staging_padding_ratio"] = value["bn_staging_padded_rows"] / routes if routes else None
        value["max_routes_per_expert"] = max((x["max_routes_per_expert"] for x in d), default=0)
        for group in ("top", "at_least", "buckets"):
            keys = d[0][group].keys() if d else ()
            value[group] = {}
            for key in keys:
                fields = {f: sum(x[group][key][f] for x in d) for f in d[0][group][key] if f != "route_fraction"}
                if group != "buckets":
                    fields["route_fraction"] = fields["routes"] / routes if routes else None
                value[group][key] = fields
        out[kind] = value
    return out


def analyze(directory):
    records, inputs, errors, seen = [], [], [], set()
    for path in sorted(Path(directory).glob("*.json")):
        raw = path.read_bytes()
        inputs.append({"file": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        try:
            record = validate(json.loads(raw))
            key = (record["band_anchor"], record["layer"])
            if key in seen:
                raise ValueError("duplicate layer/band key")
            if path.name != f"band{key[0]}-layer{key[1]}.json":
                raise ValueError("filename disagrees with metadata")
            seen.add(key)
            record["input_sha256"] = inputs[-1]["sha256"]
            records.append(record)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"file": str(path), "error": str(exc)})
    expected = {(b, layer) for b in BANDS for layer in range(40)}
    missing = [{"band_anchor": b, "layer": layer} for b, layer in sorted(expected - seen)]
    return {"schema": 1, "scope": "selected late-band diagnostic invocations; no full-run census",
            "semantics": {"k16": "issued query-row rounding model, not measured hardware instruction count",
                          "bn": "descriptor staging footprint, NOT WMMA executed rows",
                          "top_aggregate": "sum per-record top-k route counts; ranking may change by layer/band",
                          "missing": "unknown/unobserved; some layers may legitimately have no active FFN",
                          "empty_formats": "zero-route experts retain their actual format"},
            "coverage": {"expected_max_keys": 120, "valid_keys": len(seen), "missing_keys": missing,
                         "all_120_keys_present": not missing and not errors,
                         "status": "complete_selected_key_grid" if not missing and not errors else "partial",
                         "invalid_files": errors},
            "inputs": inputs, "whole_observed": aggregate(records),
            "per_band": {str(b): aggregate([r for r in records if r["band_anchor"] == b]) for b in BANDS},
            "per_layer": {str(layer): aggregate([r for r in records if r["layer"] == layer]) for layer in range(40)},
            "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = analyze(args.directory)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return bool(result["coverage"]["invalid_files"])


if __name__ == "__main__":
    raise SystemExit(main())
