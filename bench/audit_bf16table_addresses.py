#!/usr/bin/env python3
"""Offline GU packet line cardinalities; NOT cache misses or DRAM traffic.
One gate/up role, full BM128, 256 threads, 80 K64 stages, aligned base.
A uint2 table load is one8-byte request with four duplicate lanes/parity.
"""
import json

def address(layout, tid, i, ks, kind):
    row, parity, il = tid // 8 + i * 32, tid & 1, (tid & 7) // 2
    if layout == 'row_major':
        base = row * 3840 + (ks // 4) * 192
        offset = 128 + ((ks % 4) * 2 + parity) * 8 if kind == 'table' else ((ks % 4) * 2 + parity) * 16 + il * 4
    else:
        base = ((row // 4) * 80 + ks) * 192
        offset = 128 + (row % 4) * 16 + parity * 8 if kind == 'table' else (row % 4) * 32 + (parity * 4 + il) * 4
    return base + offset, 8 if kind == 'table' else 4

def lines(layout, wave, i, ks, kind, size):
    result = set()
    for tid in range(wave * 32, wave * 32 + 32):
        a, n = address(layout, tid, i, ks, kind)
        result.update(range(a // size, (a + n - 1) // size + 1))
    return result

result = {'scope': 'One weight role; gate/up doubles request sums. Unique sets assume separate aligned owners.', 'limitations': ['Line buckets are hypothetical32/64/128B service granules, not asserted hardware transactions.', 'Separate code/table load instruction sums permit cache reuse; they are NOT misses.', 'Identical unique payload over80stages; benefits depend on cache retention/coalescing.'], 'cases': []}
for size in (32, 64, 128):
    for layout in ('row_major', 'aosoa4_k64'):
        stage_sums = []
        unique = set()
        for ks in range(80):
            count = 0
            for wave in range(8):
                for i in range(4):
                    for kind in ('code', 'table'):
                        bucket = lines(layout, wave, i, ks, kind, size)
                        count += len(bucket)
                        unique.update(bucket)
            stage_sums.append(count)
        # Both layouts must encode precisely the same128*5120*192/256bytes.
        assert len(unique) * size == 491520
        result['cases'].append({'line_bytes': size, 'layout': layout, 'warp_i0_stage0_code_lines': len(lines(layout, 0, 0, 0, 'code', size)), 'warp_i0_stage0_table_lines': len(lines(layout, 0, 0, 0, 'table', size)), 'cta_stage_instruction_line_sum_min': min(stage_sums), 'cta_stage_instruction_line_sum_max': max(stage_sums), 'cta_80stage_instruction_line_sum': sum(stage_sums), 'cta_80stage_unique_lines': len(unique)})
print(json.dumps(result, indent=2))
