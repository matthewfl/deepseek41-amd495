#!/usr/bin/env python3
"""Summarize the fixed QB+4GU serial/coexecution control (no GPU)."""
import argparse,json,re,statistics
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path);a=ap.parse_args();text=(a.run/'gdb.log').read_text();rows=[]
for line in text.splitlines():
 if line.startswith('WINDOW phasetiming'):
  rows.append({k:float(v)for k,v in re.findall(r'(mode|window|calls|elapsed_GPU_ms|elapsed_wall_ms|mean_GPU_ms|mean_wall_ms)([0-9.]+)',line)})
assert len(rows)==8 and [r['mode']for r in rows]==[0,1,1,0]*2
assert all(r['elapsed_GPU_ms']>=2000 and r['elapsed_wall_ms']>=2000 for r in rows)
assert 'exited normally'in text and 'PASS QB_selector_GU_coexec'in text
assert text.count('PACKET_CHECK mode')==4
serial=statistics.mean(r['mean_GPU_ms']for r in rows if r['mode']==0);concurrent=statistics.mean(r['mean_GPU_ms']for r in rows if r['mode']==1)
rounds=[]
for i in (0,4):
 s=statistics.mean(r['mean_GPU_ms']for r in rows[i:i+4]if r['mode']==0);c=statistics.mean(r['mean_GPU_ms']for r in rows[i:i+4]if r['mode']==1);rounds.append({'serial_ms':s,'concurrent_ms':c,'speedup':s/c})
result={'scope':'one pure BF16 QB GEMM plus four distinct-input/output selector GU; synthetic operands; joined total','windows':rows,'serial_gpu_ms_mean':serial,'concurrent_gpu_ms_mean':concurrent,'speedup':serial/concurrent,'elapsed_reduction_percent':100*(1-concurrent/serial),'paired_rounds':rounds,'normal_exit':True,'all_numerical_checks_pass':True,'telemetry_samples':sum(1 for _ in (a.run/'metrics.jsonl').open()),'no_profile':True}
s=json.dumps(result,indent=2)+'\n';print(s,end='')
if a.output:a.output.write_text(s)
