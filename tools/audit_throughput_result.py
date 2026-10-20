#!/usr/bin/env python3
"""Audit uncached 64K speed results using actual autoregressive forward steps."""
import argparse
import json
import math
from pathlib import Path


def audit(result, stage):
    usage = result["usage"]
    timing = usage["timings"]
    prompt = usage["prompt_tokens"]
    outputs = usage["completion_tokens"]
    decode_ms = timing["decode_ms"]
    prefill_ms = timing["prefill_ms"]
    for value in (prompt, outputs, decode_ms, prefill_ms, result["wall_s"]):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("positive finite counts and durations required")
    steps = outputs - 1  # The first output is sampled from prefill logits.
    decode = steps * 1000 / decode_ms
    prefill = timing["prefilled_tokens"] * 1000 / prefill_ms
    checks = {
        "complete": result["status"] == "complete",
        "context_at_least_64k": prompt >= 65536
        and timing["effective_prompt_tokens"] >= 65536
        and timing["prefilled_tokens"] >= 65536,
        "at_least_128_outputs": outputs >= 128,
        "zero_cached_tokens": usage["prompt_tokens_details"]["cached_tokens"] == 0
        and timing["cached_prefix_tokens"] == 0
        and timing["cache_hit"] is False
        and timing["agent_turn_cache_hit"] is False,
        "request_under_10_minutes": result["wall_s"] <= 600,
        "decode_at_least_10": decode >= 10,
    }
    if stage == "both":
        checks["prefill_at_least_500"] = prefill >= 500
    return {
        "stage": stage,
        "passed": all(checks.values()),
        "checks": checks,
        "strict_decode_steps": steps,
        "strict_decode_tps": decode,
        "prefill_tps": prefill,
        "scope": "Speed protocol only; not quality, residency or async-IO qualification.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--stage", choices=("decode", "both"), default="both")
    args = parser.parse_args()
    try:
        report = audit(json.loads(args.result.read_text()), args.stage)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(2, f"Invalid benchmark result: {error}\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
