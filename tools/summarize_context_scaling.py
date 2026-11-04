#!/usr/bin/env python3
"""Summarize completed isolated 64K/128K fresh-prefill measurements."""
import argparse
import json
import math
from pathlib import Path
import tomllib


def case(root, label, tokens):
    summary = json.loads((root / label / 'summary.json').read_text())
    stream = json.loads((root / label / 'stream-0.json').read_text())
    if (not summary.get('accepted') or summary['streams'] != 1 or
            stream['actual_prompt_tokens'] != tokens or
            stream['prefilled_tokens'] != tokens or stream['cached_prefix_tokens'] != 0 or
            stream['committed_output_tokens'] != 1):
        raise ValueError(f'{label}: incomplete, cached, or incorrectly sized request')
    seconds = summary['prefill_shared_wall_s']
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f'{label}: invalid elapsed time')
    rate = tokens / seconds
    if not math.isclose(rate, summary['aggregate_fresh_prefill_tokens_per_s'], rel_tol=1e-9):
        raise ValueError(f'{label}: inconsistent throughput accounting')
    before = json.loads((root / f'{label}-before-metrics.json').read_text())
    after = json.loads((root / f'{label}-after-metrics.json').read_text())
    if (before['server']['active_requests'] or after['server']['active_requests'] or
            after['server']['total_requests'] - before['server']['total_requests'] != 1):
        raise ValueError(f'{label}: isolation is not established by request counters')
    old = before['backend']['owner']['route_observations']
    new = after['backend']['owner']['route_observations']
    total, native = new['total'] - old['total'], new['native'] - old['native']
    return {
        'input_tokens': tokens, 'cached_tokens': 0, 'first_token_wall_s': seconds,
        'prefill_tps': rate,
        'committed_native_route_fraction': native / total if total > 0 and 0 <= native <= total else None,
        'hot_bytes_before': before['backend']['owner']['hot_bytes'],
        'hot_bytes_after': after['backend']['owner']['hot_bytes'],
        'final_process_swap_bytes': after['backend']['memory']['process_swap_bytes'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads((args.run / 'server.toml').read_text())
    large = case(args.run, 'single128k', 131072)
    small = case(args.run, 'single64k', 65536)
    result = {
        'scope': 'one isolated systems prompt at each size; 128K first, 64K second',
        'configured_server': config['server'],
        'cases': {'single128k': large, 'single64k': small},
        'tps_ratio_128k_to_64k': large['prefill_tps'] / small['prefill_tps'],
        'time_ratio_128k_to_64k': large['first_token_wall_s'] / small['first_token_wall_s'],
        'required_four_stream_tps_for_60pct_retention': 2.4 * large['prefill_tps'],
        'per_stream_retention_if_aggregate_1600': 1600 / (4 * large['prefill_tps']),
        'limitations': [
            'No concurrent 128K measurement is implied by this report.',
            'Adaptive expert promotion and idle requantization remain enabled; actual resident versions can change.',
            'A single corpus pair is not a workload-distribution or context-only causal study.',
            'Historical 506TPS at 64K used a different chunk configuration.',
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
