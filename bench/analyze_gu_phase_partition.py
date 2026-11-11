#!/usr/bin/env python3
"""Partition a qualified GU ATT sample; raw ticks are not device utilization."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def analyze(root):
    code = json.loads((root / 'code.json').read_text())['code']
    events = collections.defaultdict(collections.Counter)
    weighted = collections.Counter()
    pins = {}
    real = sentinel = 0
    identities = set()
    for path in sorted(root.glob('se*wv*.json')):
        obj = json.loads(path.read_text())
        wave = obj['wave']
        instructions = wave['instructions']
        ops = [code[x[4]][0] for x in instructions]
        assert ops[0].startswith('s_load') and ops[-1] == 's_endpgm'
        pins[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        identities.add((wave['cu'], wave['simd']))
        matrix = [x[0] + x[2] for x, op in zip(instructions, ops) if 'wmma' in op]
        if not matrix:
            sentinel += 1
            continue
        assert len(matrix) == 5120 and matrix == sorted(matrix)
        real += 1
        spans = [('entry', wave['begin'], matrix[0])]
        for stage in range(80):
            first, last = matrix[stage * 64], matrix[stage * 64 + 63]
            spans.append(('matrix_core', first, last))
            if stage < 79:
                spans.append(('stage_frontier', last, matrix[(stage + 1) * 64]))
        spans.append(('exit', matrix[-1], wave['end']))
        assert sum(end - start for _, start, end in spans) == wave['end'] - wave['begin']
        for name, start, end in spans:
            assert end >= start
            events[start][name] += 1
            events[end][name] -= 1
            weighted[name] += end - start
    assert real and len(identities) == 1
    active = collections.Counter()
    union = collections.Counter()
    previous = min(events)
    for time, delta in sorted(events.items()):
        duration = time - previous
        count = sum(active.values())
        if count:
            union['resident'] += duration
            if active['matrix_core'] == count:
                key = 'all_in_matrix_core'
            elif active['stage_frontier'] == count:
                key = 'all_in_stage_frontier'
            elif active['matrix_core'] and active['stage_frontier'] and not (active['entry'] or active['exit']):
                key = 'mixed_core_and_frontier'
            else:
                key = 'entry_or_exit_present'
            union[key] += duration
        active.update(delta)
        assert all(value >= 0 for value in active.values())
        previous = time
    assert not any(active.values())
    assert union['resident'] == sum(v for k, v in union.items() if k != 'resident')
    return {
        'scope': 'Selected SIMD, complete real-wave lifetimes only. Core includes operand delivery and control between first/last WMMA in each K64 stage. Frontier includes codec, synchronization, operand delivery and scheduling. Neither is exclusive hardware service or removable wall time. Sentinels excluded; no device-wide extrapolation.',
        'source': str(root.resolve()), 'real_waves': real, 'sentinel_waves': sentinel,
        'cu_simd': sorted(identities), 'closure_pass': True,
        'raw_wave_ticks': dict(weighted),
        'wave_time_fraction': {k: v / sum(weighted.values()) for k, v in weighted.items()},
        'raw_selected_simd_union_ticks': dict(union),
        'selected_simd_fraction': {k: v / union['resident'] for k, v in union.items() if k != 'resident'},
        'sha256': {'code.json': hashlib.sha256((root / 'code.json').read_bytes()).hexdigest(), **pins},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ui', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.ui), indent=2))
