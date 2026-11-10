#!/usr/bin/env python3
"""CPU-only compact algorithm and warm-window receipts; no rate rescaling."""
import argparse,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--discovery',type=Path,required=True);p.add_argument('--steady',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
def fields(line):
 return dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)',line))
result={'scope':'model-free BF16 TN GEMM only; coherent7.14, no engine TPS claim','discovery':{},'steady':{}}
for role,rows in [('q_b',2048),('out_b',2048),('shared_gu',8192)]:
 stem=f'{role}-{rows}';text=(a.discovery/(stem+'.log')).read_text();algos={};meta={}
 for line in text.splitlines():
  f=fields(line)
  if line.startswith(('FILTER ','ALGO_NUMERIC ','CANDIDATE '))and 'algo_id'in f:
   k=f.pop('algo_id');algos.setdefault(k,{}).update(f)
  elif line.startswith(('ENUM ','COVERAGE ','CHECK ','ROOFLINE ')):meta[line.split()[0]]=f
 result['discovery'][stem]={'metadata':meta,'algorithms':algos}
 log=a.steady/(stem+'.log')
 if not log.exists():continue
 text=log.read_text();meta={}
 for line in text.splitlines():
  if line.startswith(('ENUM ','COVERAGE ','CHECK ','ROOFLINE ')):meta[line.split()[0]]=fields(line)
 events=[json.loads(s)for s in(a.steady/(stem+'.events.jsonl')).read_text().splitlines()]
 starts=[e['monotonic_ns']for e in events if e['line'].startswith('WARMUP_END')]
 ends=[e['monotonic_ns']for e in events if e['line'].startswith('FINAL_WINDOW')]
 samples=[]
 if starts and ends:
  for s in(a.steady/(stem+'.telemetry.jsonl')).read_text().splitlines():
   x=json.loads(s)
   if starts[-1]<=x['monotonic_ns']<=ends[-1]:samples.append(x)
 telemetry={}
 for path in sorted({p for x in samples for p in x['values']}):
  v=[float(x['values'][path])for x in samples if path in x['values']and x['values'][path].isdigit()]
  if v:telemetry[path]={'samples':len(v),'raw_min':min(v),'raw_median':statistics.median(v),'raw_max':max(v),'unit':'Hz'if 'freq'in path else'uW'}
 windows=[fields(e['line'])for e in events if e['line'].startswith('FINAL_WINDOW')]
 result['steady'][stem]={'metadata':meta,'final_windows':windows,'telemetry_after_warmup_through_last_window':telemetry}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
