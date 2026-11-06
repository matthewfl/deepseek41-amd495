#!/usr/bin/env python3
"""Offline source-lane operand census for a completed, marker-bounded HIP trace."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--profile', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
profile = args.profile.resolve()
analysis_path = profile / 'analysis.json'
analysis = json.loads(analysis_path.read_text())
trace = profile / 'sdk/cohort-prefill128k4_kernel_trace.csv'
commit = json.loads((profile / 'PLAN.json').read_text())['runtime_commit']
repo = Path(__file__).resolve().parents[1]
sources = {}
for name in ['fattn-ds41-fused64.cuh', 'fattn-ds41-two-pass.cuh', 'fattn.cu']:
    path = 'runtime/deps/llama.cpp/ggml/src/ggml-cuda/' + name
    contents = subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=repo)
    sources[path] = hashlib.sha256(contents).hexdigest()
start, end = analysis['begin_ns'], analysis['end_ns']
stages = {}
for key in ['pack', 'consumer', 'inverse']:
    stages[key] = {'calls': 0, 'query_rows': 0, 'duration_s': 0.0, 'shapes': collections.Counter()}
with trace.open() as source:
    for row in csv.DictReader(source):
        left = max(start, int(row['Start_Timestamp']))
        right = min(end, int(row['End_Timestamp']))
        if left >= right:
            continue
        name = row['Kernel_Name']
        if 'ds41_prefill_fused64::kernel(' in name:
            stage, work_per_query, threads = 'consumer', 512, 512
        elif 'ds41_prefill_fused64::inverse_rope(' in name:
            stage, work_per_query, threads = 'inverse', 2048, 256
        elif 'ds4_prefill_two_pass::pack_q(' in name:
            stage, work_per_query, threads = 'pack', 16384, 256
        else:
            continue
        gx, gy, gz = [int(row[f'Grid_Size_{axis}']) for axis in 'XYZ']
        assert gy == gz == 1 and int(row['Workgroup_Size_X']) == threads
        assert gx % work_per_query == 0
        queries = gx // work_per_query
        assert queries in [1024, 2048], (stage, queries)
        item = stages[stage]
        item['calls'] += 1
        item['query_rows'] += queries
        item['duration_s'] += (right-left) / 1e9
        item['shapes'][str(queries)] += 1
assert len({(x['calls'], x['query_rows']) for x in stages.values()}) == 1
# Bytes count scalar/vector source-lane operands before cache, broadcast,
# compiler folding, memory-transaction sizing or downstream compression.
for key, item in stages.items():
    q = item['query_rows']
    if key == 'pack':
        reads = [q*64*512*4]*2
        writes = q*64*512*2
        additional = {'forward_rope_coefficient_source_bytes': [0, q*64*64*4]}
    elif key == 'consumer':
        # load_frag reads each 16-element fragment in both half waves.
        reads = [q*2*64*512*2, q*(2*64*512*2+640*512*2)]
        writes = q*64*512*4
        additional = {'packed_query_unique_bytes': q*64*512*2,
                      'KV_source_bytes': [0, q*640*512*2],
                      'compressed_ID_source_occurrence_bytes': [0, q*512*64*4],
                      'sink_source_occurrence_bytes': q*512*4,
                      'initial_bounds_and_count_source_occurrence_bytes': q*512*3*4,
                      'rectangular_dot_FLOPs': [0, q*4*64*640*512]}
    else:
        reads = [q*64*64*4]*2
        writes = q*64*64*4
        additional = {'inverse_rope_coefficient_source_bytes': q*64*64*4}
    item['main_operand_read_bytes'] = reads
    item['main_operand_write_bytes'] = writes
    item['main_operand_total_GB'] = [(x+writes)/1e9 for x in reads]
    item['main_operand_GB_per_active_s'] = [x/item['duration_s'] for x in item['main_operand_total_GB']]
    item['additional_not_in_main_total'] = additional
    item['shapes'] = dict(item['shapes'])
family_s = sum(value['sum_s'] for key, value in analysis['families'].items()
               if key == 'attention' or key.startswith('attention_'))
covered_s = sum(x['duration_s'] for x in stages.values())
total_read = [sum(x['main_operand_read_bytes'][i] for x in stages.values()) for i in [0, 1]]
total_write = sum(x['main_operand_write_bytes'] for x in stages.values())
result = {'scope': 'Completed older traced four fresh128K run; fused subset only, no physical DDR estimate',
          'source_commit': commit, 'frozen_source_sha256': sources,
          'trace': str(trace), 'trace_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
          'interval': {'begin_ns': start, 'end_ns': end}, 'stages': stages,
          'attention_family_s': family_s, 'covered_s': covered_s,
          'unmodeled_attention_remainder_s': family_s-covered_s,
          'combined_main_operand_read_bytes': total_read,
          'combined_main_operand_write_bytes': total_write,
          'combined_main_operand_GB_per_covered_s': [(x+total_write)/1e9/covered_s for x in total_read],
          'limitations': ['KV bound is intentionally zero-to640 valid keys/query; counts, bounds and ID validity absent from trace.',
                         'Main totals exclude metadata, RoPE coefficients, instruction fetch and cache-line transaction amplification.',
                         'Lane-source bytes are not issued VMEM bytes, cache-miss traffic, calibrated SMU requests or physical DDR.',
                         'No old two-pass score/probability tensor traffic is assigned to fused consumer.',
                         'Unmodeled fallback remainder remains unknown; do not extend this subtotal to all attention.']}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({'covered_s': covered_s, 'remainder_s': family_s-covered_s, 'stages': stages}, indent=2))
