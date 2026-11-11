#!/usr/bin/env python3
"""Offline whole-operator ATT integrity, instruction mix and frontier audit."""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import subprocess
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('artifact', type=pathlib.Path)
args = ap.parse_args()
p = args.artifact.resolve()
capture = p / 'att-v1/capture'
sha = lambda f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
run = json.loads((p / 'att-v1/run-result.json').read_text())
assert run['exit'] == 0 and run['reason'] == 'normal'
assert run['native_maps_pass'] and run['pins_before_after_equal'] and not run['telemetry_errors']
closure = json.loads((p / 'att-v1/selection-closure.json').read_text())
module = pathlib.Path(json.loads((p / 'build-plan.json').read_text())['module'])
assert sha(module) == closure['selected_HSACO_sha256']
ui, = [f for f in capture.glob('ui_output*') if f.is_dir()]
assert int(re.search(r'_dispatch_(\d+)', ui.name)[1]) == int(closure['selected_matching_dispatch_id'])
code = json.loads((ui / 'code.json').read_text())['code']
objects = {int(re.search(r'id_(\d+)', f.name)[1]): f for f in capture.glob('*code_object*.out')}
object_id, = [i for i, f in objects.items() if sha(f) == sha(module)]
symbol = 'qb_dispatch_1_matmul_like_2048x32768x1280_bf16xbf16xf32'
elf = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf', '--symbols', str(module)], text=True)
bounds = {(int(a, 16), int(b)) for a, b in re.findall(
    r'([0-9a-f]{16})\s+(\d+)\s+FUNC\s+GLOBAL\s+PROTECTED\s+\d+\s+' + symbol + r'\b', elf)}
(entry, size), = bounds
mix = collections.Counter()
sites = collections.defaultdict(list)
cadence = collections.defaultdict(list)
phases = collections.defaultdict(list)
accepted = []

def stats(values):
    return {'count': len(values), 'min': min(values), 'median': float(np.median(values)),
            'mean': float(np.mean(values)), 'p90': float(np.percentile(values, 90)), 'max': max(values)}

for f in sorted(ui.glob('se*wv*.json')):
    d = json.loads(f.read_text())
    w = d['wave']
    ins = w['instructions']
    ops = [code[x[4]][0] for x in ins]
    pcs = [code[x[4]][5] for x in ins]
    assert pcs[0] == entry and ops[-1] == 's_endpgm', f
    assert all(code[x[4]][4] == object_id and entry <= code[x[4]][5] < entry + size for x in ins), f
    assert all(op and not op.startswith(';') and 'unknown' not in op.lower() for op in ops), f
    assert w['cu'] == 1 and w['simd'] == 0, f
    assert all(x[2] >= 0 and w['begin'] <= x[0] + x[2] <= w['end'] for x in ins), f
    assert all(a[0] <= b[0] and a[0] + a[2] <= b[0] + b[2] for a, b in zip(ins, ins[1:])), f
    mm = [x[0] + x[2] for x, op in zip(ins, ops) if 'wmma' in op]
    assert len(mm) == 1280 and sum(op.startswith('s_barrier') for op in ops) == 80, f
    # Writer sanity is additional to the independent entry/end/module/count checks.
    assert d['num_insts'] == d['num_stitched'], f
    accepted.append(f.name)
    phases['entry_to_first_WMMA'].append(mm[0] - w['begin'])
    phases['first_to_last_WMMA'].append(mm[-1] - mm[0])
    phases['last_WMMA_to_end'].append(w['end'] - mm[-1])
    phases['lifetime'].append(w['end'] - w['begin'])
    for i, (a, b) in enumerate(zip(mm, mm[1:])):
        group = 'K32_frontier' if i % 32 == 31 else 'K16_frontier' if i % 16 == 15 else 'within_K16'
        cadence[group].append(b - a)
    for x, op, pc in zip(ins, ops, pcs):
        group = ('WMMA' if 'wmma' in op else 'LDS' if op.startswith('ds_') else
                 'VMEMload' if op.startswith(('buffer_load', 'global_load', 'flat_load')) else
                 'VMEMstore' if op.startswith(('buffer_store', 'global_store', 'flat_store')) else
                 'barrier' if 'barrier' in op else 'wait' if 'wait' in op else
                 'otherVALU' if op.startswith('v_') else 'SALUcontrol')
        mix[group] += 1
        if 'wait' in op or 'barrier' in op:
            sites[(pc, op)].append(x[2])
assert accepted
result = {'status': 'PASS_ALL_OBSERVED_WAVES', 'accepted_waves': len(accepted),
          'accepted_wave_files': accepted, 'excluded_waves': [], 'module_sha256': sha(module),
          'scope': 'One warmed fused operator on CU1/SIMD0. Raw ATT ticks; no global idle, physical cycles or exclusive wall savings inferred.',
          'selection': closure, 'entry_PC': entry, 'function_bytes': size,
          'instruction_entries_per_wave': {k: v / len(accepted) for k, v in mix.items()},
          'phase_raw_ticks': {k: stats(v) for k, v in phases.items()},
          'WMMA_successor_raw_ticks': {k: stats(v) for k, v in cadence.items()},
          'wait_sites': [{'PC': pc, 'op': op, 'preissue_raw_ticks': stats(v)} for (pc, op), v in sorted(sites.items())],
          'code_json_sha256': sha(ui / 'code.json')}
(p / 'att-v1/analysis.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['status', 'accepted_waves', 'instruction_entries_per_wave', 'phase_raw_ticks', 'WMMA_successor_raw_ticks']}, indent=2))
for site in sorted(result['wait_sites'], key=lambda x: x['preissue_raw_ticks']['mean'], reverse=True)[:12]:
    print(hex(site['PC']), site['op'], site['preissue_raw_ticks'])
