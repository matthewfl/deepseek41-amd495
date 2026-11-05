#!/usr/bin/env python3
"""Read-only window-aligned summary; sysfs samples are averaged sensors, not instant clocks."""
import argparse,json,pathlib,re,statistics
p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);a=p.parse_args();root=a.directory
samples=[json.loads(x) for x in (root/'telemetry.jsonl').read_text().splitlines()];windows=[];warmup=False
for line in (root/'run.log').read_text().splitlines():
 if 'WARMUP_BEGIN' in line:warmup=True
 if 'WARMUP_END' in line:warmup=False
 m=re.match(r'(\d+) BEGIN entropy=(\d+)',line)
 if m:current={'begin_ns':int(m[1]),'entropy':int(m[2]),'warmup':warmup}
 m=re.match(r'(\d+) END entropy=(\d+) event_ms=([\d.]+)',line)
 if m:
  current.update(end_ns=int(m[1]),event_ms=float(m[3]));s=[v for v in samples if current['begin_ns']<=v['monotonic_ns']<=current['end_ns']];current['samples']=len(s)
  for suffix,scale,name in [('power1_average',1e6,'power_W'),('freq1_input',1e9,'clock_GHz')]:
   current[name]=[float(v)/scale for x in s for k,v in x['values'].items() if k.endswith(suffix)]
 m=re.search(r'RESULT entropy=(\d+) mean_ms=([\d.]+) TFps=([\d.]+) repeats=(\d+)',line)
 if m:current.update(mean_ms=float(m[2]),TFps=float(m[3]),repeats=int(m[4]));windows.append(current)
result={'windows':windows,'sensor_caveat':'50ms polling of averaged sysfs sensors; filtering/lag unknown; no instantaneous power-limit attribution'}
for mode in [0,1]:
 rows=[v for v in windows if v['entropy']==mode and not v['warmup']]
 summary={'event_ms_sum':sum(v['event_ms'] for v in rows),'samples':sum(v['samples'] for v in rows),'median_window_ms':statistics.median(v['mean_ms'] for v in rows),'median_window_TFps':statistics.median(v['TFps'] for v in rows)}
 for name in ['power_W','clock_GHz']:
  v=[x for row in rows for x in row[name]];summary[name]={'mean':statistics.mean(v),'min':min(v),'max':max(v),'count':len(v)} if v else None
 result[str(mode)]=summary
print(json.dumps(result,indent=2))
