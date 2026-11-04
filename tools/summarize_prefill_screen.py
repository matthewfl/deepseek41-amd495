#!/usr/bin/env python3
"""Bound an unfinished fresh-prefill cohort from observed live telemetry.

This deliberately does not report measured completed TPS. The elapsed interval
between two observations with every request still active and no completions is
a lower bound on the eventual shared request-to-first-token interval.
"""
import argparse
import json
import math
from pathlib import Path


def summarize(root, streams, tokens, isolated_tps):
    prompts = [json.loads((root / f'prompt-{i}.json').read_text()) for i in range(streams)]
    if any(p['tokens'] != tokens for p in prompts):
        raise ValueError('prompt token count differs from requested fresh context')
    samples = [json.loads(line) for line in (root / 'telemetry.jsonl').read_text().splitlines()]
    initial = samples[0]['metrics']['server']['total_requests']
    active = []
    for sample in samples:
        server = sample['metrics']['server']
        if server['total_requests'] != initial:
            raise ValueError('completion observed; use completed-request accounting instead')
        if server['active_requests'] == streams and server['phase'] == 'prefill':
            active.append(sample['elapsed_s'])
    seconds = active[-1] - active[0] if len(active) > 1 else 0
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('insufficient live observations to establish a positive interval')
    bound = streams * tokens / seconds
    return {
        'scope': 'unfinished fresh-prefill screening bound; not completed TPS',
        'streams': streams, 'requested_tokens_per_stream': tokens,
        'first_all_active_prefill_elapsed_s': active[0],
        'last_all_active_prefill_elapsed_s': active[-1],
        'shared_wall_lower_bound_s': seconds,
        'eventual_aggregate_tps_upper_bound': bound,
        'isolated_prefill_tps': isolated_tps,
        'eventual_per_stream_retention_upper_bound': bound / (streams * isolated_tps),
        'completed_request_counter_unchanged': initial,
        'limitations': [
            'Requires independent launch evidence of fresh prompts and no prefix restoration.',
            'This bounds eventual completion of this run; it is not a universal engine limit.',
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--streams', type=int, required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--isolated-tps', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.streams < 1 or args.tokens < 1 or not math.isfinite(args.isolated_tps) or args.isolated_tps <= 0:
        parser.error('positive stream/token counts and finite positive isolated TPS required')
    result = summarize(args.run, args.streams, args.tokens, args.isolated_tps)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
