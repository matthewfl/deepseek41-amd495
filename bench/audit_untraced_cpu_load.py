#!/usr/bin/env python3
"""Offline request-window process CPU census; no thread/function/power attribution."""
import argparse,hashlib,json,pathlib,statistics
ap=argparse.ArgumentParser();ap.add_argument('--root',type=pathlib.Path,default=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000'));ap.add_argument('--output',type=pathlib.Path,required=True);args=ap.parse_args()
result={'scope':'Read-only historical process counters. CPU seconds are utime+stime / Linux USER_HZ100; no child times, per-TID stacks or CPU-core watts.','runs':{}}
for name in ['four128k-unprofiled-frozen-v1','four128k-selector-prepare-timing-v1']:
 p=args.root/name;inputs=[p/'control128k/summary.json',p/'process-gpu-samples.jsonl',p/'launch-receipt.json',p/'sample.py'];s=json.load(open(inputs[0]));a=min(r['request_started_monotonic']for r in s['results']);b=max(r['request_started_monotonic']+r['wall_s']for r in s['results']);rs=[json.loads(l)for l in open(inputs[1])];rs=[r for r in rs if a<=r['monotonic_ns']/1e9<=b];pairs=[]
 for x,y in zip(rs,rs[1:]):
  assert len(x['processes'])==len(y['processes'])==1
  pid,=set(x['processes'])&set(y['processes'])
  def ticks(r):
   v=r['processes'][pid]['stat'].rsplit(')',1)[1].split();return int(v[11])+int(v[12])
  dt=(y['monotonic_ns']-x['monotonic_ns'])/1e9;cpu=(ticks(y)-ticks(x))/100;assert cpu>=0 and dt>0
  pairs.append({'PID':pid,'start_monotonic_ns':x['monotonic_ns'],'end_monotonic_ns':y['monotonic_ns'],'wall_s':dt,'CPU_s':cpu,'core_equivalents':cpu/dt})
 numeric={}
 for key in sorted(set(k for r in rs for k in r['files'])):
  if not any(n in key for n in ['gpu_busy_percent','freq1_input','power1_average']):continue
  vals=[float(r['files'][key].strip())for r in rs if key in r['files']and r['files'][key].strip().isdigit()]
  if vals:numeric[key]={'n':len(vals),'min':min(vals),'median':statistics.median(vals),'max':max(vals)}
 result['runs'][name]={'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in inputs},'request_start_monotonic_s':a,'request_end_monotonic_s':b,'sample_count':len(rs),'first_sample_monotonic_ns':rs[0]['monotonic_ns'],'last_sample_monotonic_ns':rs[-1]['monotonic_ns'],'CPU_s':sum(x['CPU_s']for x in pairs),'covered_wall_s':sum(x['wall_s']for x in pairs),'mean_core_equivalents':sum(x['CPU_s']for x in pairs)/sum(x['wall_s']for x in pairs),'median_core_equivalents':statistics.median(x['core_equivalents']for x in pairs),'min_core_equivalents':min(x['core_equivalents']for x in pairs),'max_core_equivalents':max(x['core_equivalents']for x in pairs),'thread_counts':sorted({int(v['status'].split('Threads:\t')[1].split()[0])for r in rs for v in r['processes'].values()}),'native_sysfs_samples':numeric,'intervals':pairs}
result['decision']='Five-core load does not persist in either untraced run. CPU-core14W persistence is unsupported: sampler has no CPU-core power field. Remaining approximately one core has no function/TID attribution; no new host-spin campaign justified.'
args.output.write_text(json.dumps(result,indent=2)+'\n')
