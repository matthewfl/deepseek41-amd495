#!/usr/bin/env python3
"""Attribute selected-region SDK kernels for the all-compact bulk FFN fixture."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('profile', type=Path)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
markers = [r for r in csv.DictReader((a.profile/'prefill-ffn_marker_api_trace.csv').open())
           if r['Domain'] == 'MARKER_CORE_RANGE_API' and r['Function'].startswith('prefill_ffn ')]
kernels = list(csv.DictReader((a.profile/'prefill-ffn_kernel_trace.csv').open()))
assert len(markers) == 6, 'Expected one selected split/packed region per three rosters'

def family(name):
    for text, result in [('mmb_routed_glu_kernel', 'compact_GU'),
                         ('mmb_routed_kernel', 'compact_down'),
                         ('native_gate_up', 'native_GU_inactive'),
                         ('native_project', 'native_down_inactive'),
                         ('native_hidden', 'native_hidden_mask'),
                         ('bulk_input', 'input_BF16_FP8'),
                         ('mm_ids_helper', 'grouping'),
                         ('build_desc', 'grouping'),
                         ('bulk_combine', 'combine'),
                         ('copyBuffer', 'input_packing'),
                         ('k_copy_batch', 'output_scatter')]:
        if text in name:
            return result
    raise ValueError('Unclassified kernel: '+name)

result = []
assigned = set()
for marker in markers:
    start, end = int(marker['Start_Timestamp']), int(marker['End_Timestamp'])
    by = defaultdict(lambda: {'ms': 0, 'count': 0})
    details = []
    for i, kernel in enumerate(kernels):
        ka, kb = int(kernel['Start_Timestamp']), int(kernel['End_Timestamp'])
        if start <= ka and kb <= end:
            assert i not in assigned
            assigned.add(i)
            category = family(kernel['Kernel_Name'])
            by[category]['ms'] += (kb-ka)/1e6
            by[category]['count'] += 1
            details.append({key: kernel[key] for key in ('Kernel_Name', 'VGPR_Count',
                            'LDS_Block_Size', 'Scratch_Size', 'Grid_Size_X', 'Grid_Size_Y')})
    result.append({'marker': marker['Function'], 'marker_wall_ms': (end-start)/1e6,
                   'kernel_sum_ms': sum(v['ms'] for v in by.values()),
                   'kernel_count': sum(v['count'] for v in by.values()),
                   'families': dict(by), 'kernel_metadata': details})
assert len(assigned) == len(kernels), 'Unexpected out-of-region kernels'
a.output.write_text(json.dumps({'scope': 'Selected instrumented kernel attribution, not serving throughput',
                                'rocm_sdk': '7.14.0', 'regions': result}, indent=2)+'\n')
for r in result:
    print(r['marker'], 'wall_ms=', round(r['marker_wall_ms'], 3),
          {key: round(v['ms'], 3) for key, v in r['families'].items()})
