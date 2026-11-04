#!/usr/bin/env python3
"""Summarize paired native cohort intervals; this is not HTTP or GPU-kernel TPS."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

NUMBER = re.compile(r"\b([a-zA-Z_][a-zA-Z_0-9]*)=(-?\d+(?:\.\d+)?)")
FIELDS = ('step', 'full_build', 'full_set', 'full_compute', 'full_read', 'engram_wait')


def values(line):
    return {key: float(value) for key, value in NUMBER.findall(line)}


def analyze(lines, streams=4, target_tps=40.0):
    if streams < 1 or target_tps <= 0:
        raise ValueError('streams and target TPS must be positive')
    pending = None
    rows, replay_samples, errors = [], [], []
    for line_number, line in enumerate(lines, 1):
        if '[ds41-mtp-cohort-execution]' in line:
            replay_samples.append({'line': line_number, 'text': line.strip()})
        if '[deepseek4-timing] paged-mtp-cohort ' in line:
            if pending is not None:
                errors.append(f'line {line_number}: previous target interval has no cohort row')
            pending = (line_number, values(line))
        elif '[ds41-mtp-cohort] ' in line:
            row = values(line)
            pair, pending = pending, None
            if row.get('streams') != streams:
                continue
            if pair is None:
                errors.append(f'line {line_number}: cohort row has no target interval')
                continue
            timing_line, timing = pair
            if timing.get('tokens') != row.get('verify_rows') or timing.get('steps') != 1:
                errors.append(f'line {line_number}: target interval at {timing_line} has a different shape')
                continue
            if not all(key in timing for key in FIELDS) or not all(
                    key in row for key in ('emitted', 'verify_rows', 'wall_ms')):
                errors.append(f'line {line_number}: incomplete timing or cohort fields')
                continue
            row.update({key: timing[key] for key in FIELDS})
            row['line'] = line_number
            rows.append(row)
    # A trailing interval can be an actively executing/logging round. Keep it
    # explicit, never pair it with a preceding or future observation by guess.
    result = {
        'scope': 'Native cohort host intervals, not HTTP throughput or GPU kernel duration sums',
        'streams': streams, 'target_tps': target_tps,
        'rounds': len(rows), 'pairing_errors': errors,
        'trailing_unpaired_timing_line': pending[0] if pending else None,
        'replay_samples': replay_samples, 'rows': rows,
    }
    if not rows:
        return result
    emitted = sum(row['emitted'] for row in rows)
    wall = sum(row['wall_ms'] for row in rows)
    mean = lambda key: statistics.mean(row[key] for row in rows)
    result.update({
        'emitted': emitted, 'verified_rows': sum(row['verify_rows'] for row in rows),
        'width_histogram': dict(sorted(Counter(int(row['verify_rows']) for row in rows).items())),
        'mean_wall_ms': mean('wall_ms'), 'mean_emitted_per_round': mean('emitted'),
        'required_mean_round_ms_at_target': mean('emitted') * 1000 / target_tps,
        'native_emitted_per_round_wall_second': emitted * 1000 / wall,
        'paired_host_mean_ms': {key: mean(key) for key in FIELDS},
        'wall_minus_target_step_mean_ms': mean('wall_ms') - mean('step'),
    })
    result['by_width'] = {}
    for width in sorted({int(row['verify_rows']) for row in rows}):
        group = [row for row in rows if row['verify_rows'] == width]
        yield_mean = statistics.mean(row['emitted'] for row in group)
        result['by_width'][str(width)] = {
            'rounds': len(group), 'mean_emitted_per_round': yield_mean,
            'mean_wall_ms': statistics.mean(row['wall_ms'] for row in group),
            'required_mean_round_ms_at_target': yield_mean * 1000 / target_tps,
            'paired_host_mean_ms': {
                key: statistics.mean(row[key] for row in group) for key in FIELDS},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--streams', type=int, default=4)
    parser.add_argument('--target-tps', type=float, default=40)
    parser.add_argument('--start-line', type=int, default=1, help='Inclusive, one-based')
    parser.add_argument('--end-line', type=int, help='Inclusive, one-based')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.start_line < 1 or (args.end_line is not None and args.end_line < args.start_line):
        parser.error('invalid line range')
    lines = args.log.read_text().splitlines()[args.start_line - 1:args.end_line]
    result = analyze(lines, args.streams, args.target_tps)
    result.update(source=str(args.log.resolve()), source_start_line=args.start_line,
                  source_end_line=args.end_line)
    payload = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end='')
    if result['pairing_errors']:
        raise SystemExit(2)
    if not result['rounds']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
