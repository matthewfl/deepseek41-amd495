#!/usr/bin/env python3
"""Measure HIP allocation API intervals inside a concurrent prefill clock.

This measures temporal overlap, not causality. CPU-only; run after profiling,
not concurrently with a GPU benchmark.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from analyze_profile import rows, union_ns


def merged(intervals):
    result = []
    for left, right in sorted(intervals):
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(right, result[-1][1]))
        else:
            result.append((left, right))
    return result


def intersection_ns(left, right):
    i = j = total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--streams', type=Path, required=True)
    parser.add_argument('--kernels', type=Path, required=True)
    parser.add_argument('--hip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    streams = [json.loads(path.read_text()) for path in sorted(args.streams.glob('stream-*.json'))]
    if len(streams) != 4 or any(s.get('error') for s in streams):
        raise ValueError('four completed request records required')
    begin = int(min(s['request_started_monotonic'] for s in streams) * 1e9)
    end = int(max(s['request_started_monotonic'] + s['time_to_first_token_s'] for s in streams) * 1e9)
    def clipped(path):
        for left, right, _, _, name in rows(path):
            left, right = max(begin, left), min(end, right)
            if left < right:
                yield left, right, name
    kernels = merged([(a, b) for a, b, _ in clipped(args.kernels)])
    if not kernels:
        raise ValueError('no kernels in request clock; verify SDK clock alignment')
    apis = defaultdict(list)
    allocations = []
    for left, right, name in clipped(args.hip):
        apis[name].append((left, right))
        if re.search(r'hip(?:Host(?:Malloc|Free|Alloc|Register|Unregister)|Malloc|Free|Mem(?:Create|Release|Map|Unmap))', name):
            allocations.append((left, right))
    allocations = merged(allocations)
    occupied = union_ns(kernels)
    allocation_union = union_ns(allocations)
    result = {
        'clock': 'SDK CLOCK_MONOTONIC assumed; no independent calibration',
        'wall_s': (end-begin)/1e9,
        'kernel_union_s': occupied/1e9,
        'kernel_uncovered_s': (end-begin-occupied)/1e9,
        'allocation_api_union_s': allocation_union/1e9,
        'allocation_api_outside_kernel_s': (allocation_union-intersection_ns(allocations, kernels))/1e9,
        'hip_api_totals': sorted([
            {'name': name, 'count': len(events), 'sum_s': sum(b-a for a, b in events)/1e9,
             'union_s': union_ns(sorted(events))/1e9}
            for name, events in apis.items()], key=lambda item: item['sum_s'], reverse=True),
        'limitations': ['No causal critical-path attribution.',
            'Kernel coverage excludes DMA; HIP copy API duration is not GPU DMA duration.',
            'Host calloc, metadata building and driver internals are not separately traced.',
            'API sums can overlap across threads; interval unions avoid double counting.'],
    }
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'hip_api_totals'}, indent=2))


if __name__ == '__main__':
    main()
