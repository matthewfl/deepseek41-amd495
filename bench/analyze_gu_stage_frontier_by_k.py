#!/usr/bin/env python3
"""Offline K64 frontier gaps; raw ATT ticks, not wall-time attribution."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
report = {'predicate': 'Successful WMMA issue = instruction time + stall. '
          'Per-wave gap from last WMMA of K64 stage s-1 to first of stage s.',
          'limits': ['One sampled WGP/SIMD; raw ticks cannot be converted to cycles or seconds.',
                     'Per-wave gap statistics are not additive device time or utilization.',
                     'Later K stages in a first invocation are not a warmed repeated invocation.'],
          'dispatches': {}}
for ui in sorted(args.capture.glob('ui_output*')):
    code_path = ui / 'code.json'
    code = json.loads(code_path.read_text())['code']
    buckets = {'01-09': [], '10-39': [], '40-79': []}
    hashes = {'code.json': hashlib.sha256(code_path.read_bytes()).hexdigest()}
    wave_count = 0
    for path in sorted(ui.glob('se*wv*.json')):
        data = path.read_bytes()
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        wave = json.loads(data)['wave']
        assert (wave['cu'], wave['simd']) == (1, 0)
        issues = [t + stall for t, _, stall, _, index in wave['instructions']
                  if 'wmma' in code[index][0]]
        assert len(issues) == 5120
        assert all(b >= a for a, b in zip(issues, issues[1:]))
        wave_count += 1
        for stage in range(1, 80):
            bucket = '01-09' if stage < 10 else ('10-39' if stage < 40 else '40-79')
            buckets[bucket].append(issues[stage * 64] - issues[stage * 64 - 1])
    assert wave_count == 16
    report['dispatches'][ui.name] = {
        'observed_complete_waves': wave_count, 'input_sha256': hashes,
        'frontier_gap_ticks': {
            key: {'count': len(values), 'p50': float(np.median(values)),
                  'p90': float(np.percentile(values, 90)),
                  'p99': float(np.percentile(values, 99)), 'max': max(values)}
            for key, values in buckets.items()}}
assert len(report['dispatches']) == 2
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + '\n')
print(args.output)
