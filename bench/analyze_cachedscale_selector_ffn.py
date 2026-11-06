#!/usr/bin/env python3
"""Offline cached-scale complete mixed-FFN ABBA and raw telemetry summary."""
import argparse
import json
from pathlib import Path
import re
import statistics
import struct

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('artifact', type=Path)
parser.add_argument('--output', type=Path)
args = parser.parse_args()
p = args.artifact
receipt = json.loads((p/'receipt.json').read_text())
assert receipt['returncode'] == 0
log = (p/'gdb.log').read_text()
assert 'exited normally' in log
assert 'PASS full_FFN_selector_BIG_modes01_outputs_hidden_routed_journals_immutable_refund' in log
assert 'POST_TIMING candidate_poisoned_exact1' in log
marks = [json.loads(line) for line in (p/'stdout-marks.jsonl').read_text().splitlines()]
samples = [json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines()]
windows = []
for mark in marks:
    match = re.search(r'WINDOW mode(\d) count(\d) GPU_ms([\d.]+) wall_ms([\d.]+) elapsed_GPU_ms([\d.]+)', mark['line'])
    if not match:
        continue
    mode, calls = int(match[1]), int(match[2])
    gpu, wall, elapsed = map(float, match.group(3, 4, 5))
    end = mark['mono_ns']
    start = end-int(wall*calls*1e6)
    selected = [bytes.fromhex(sample['raw_hex']) for sample in samples
                if start <= (sample['mono_begin_ns']+sample['mono_end_ns'])//2 <= end]
    assert all(len(raw) == 264 and struct.unpack_from('<HBB', raw) == (264, 3, 0) for raw in selected)
    windows.append({'mode': mode, 'calls': calls, 'GPU_ms': gpu, 'wall_ms': wall,
                    'elapsed_GPU_ms': elapsed, 'telemetry_samples': len(selected),
                    'gfxclk_raw_mean': statistics.mean(struct.unpack_from('<H', raw, 174)[0]
                                                       for raw in selected) if selected else None})
assert [window['mode'] for window in windows] == [0, 1, 1, 0]
assert all(window['elapsed_GPU_ms'] >= 2000 and window['calls'] >= 3 for window in windows)
means = [statistics.mean(window['GPU_ms'] for window in windows if window['mode'] == arm)
         for arm in [0, 1]]
result = {'scope': 'ONE complete8192-row mixedFFN ABBA; two>=2second GPUwindows/arm; no serving throughput or confidence interval',
          'windows': windows, 'baseline_mean_ms': means[0], 'candidate_mean_ms': means[1],
          'speedup': means[0]/means[1], 'elapsed_cut_percent': 100*(1-means[1]/means[0]),
          'telemetry_scope': 'raw GPUmetrics gfxclock offset174; approximate host-window/firmware-filtered association, not causal attribution',
          'all_checks_passed': True, 'capture_replay_qualified': False, 'modes': {'0':'original canonical fullFFN','1':'cachedscale GLOBAL-selector BIG fullFFN'}, 'baseline_last_over_first':windows[3]['GPU_ms']/windows[0]['GPU_ms'], 'candidate_second_over_first':windows[2]['GPU_ms']/windows[1]['GPU_ms'], 'scope_limits':'single ABBA withdrift; changedvaryingcompactscales versuspriorglobalcontrol; no precise incremental comparison acrossruns'}
text = json.dumps(result, indent=2)+'\n'
if args.output:
    args.output.write_text(text)
print(text, end='')
