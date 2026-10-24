import json,csv,pathlib,bisect,collections,sys
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from analyze_profile import union_ns
r=pathlib.Path(sys.argv[1]);j=json.loads((r/'system-analysis-independent.json').read_text())
markers=list(csv.DictReader((r/'profile/server_marker_api_trace.csv').open()))
target=sorted((int(x['Start_Timestamp']),int(x['End_Timestamp'])) for x in markers if x['Function'].startswith('ds4.paged_gathered_step'))
def overlap(a,b,spans):
 return sum(max(0,min(b,y)-max(a,x)) for x,y in spans if x<b and y>a)
for c in j['cases']:
 if c['name']=='warmup':continue
 a,b=c['summary']['begin_monotonic_ns'],c['summary']['end_monotonic_ns'];n=c['summary']['steps']
 ts=[(x,y) for x,y in target if a<=x<y<=b];g=collections.defaultdict(lambda:[0,0]);hc=collections.defaultdict(lambda:[0,0]);apis=collections.defaultdict(lambda:[0,0,0,0])
 for x in csv.DictReader((r/'profile/server_kernel_trace.csv').open()):
  x0,x1=int(x['Start_Timestamp']),int(x['End_Timestamp'])
  if x0>=b or x1<=a:continue
  x0,x1=max(a,x0),min(b,x1);ov=overlap(x0,x1,ts);g['target_gathered'][0]+=bool(ov);g['target_gathered'][1]+=ov;g['outside_target'][0]+=ov==0;g['outside_target'][1]+=x1-x0-ov
  if any(k in x['Kernel_Name'] for k in ('ds4_hc','hc_boundary','hc_expand','hc_collapse')):
   hc[x['Kernel_Name']][0]+=1;hc[x['Kernel_Name']][1]+=x1-x0
 for x in csv.DictReader((r/'profile/server_hip_api_trace.csv').open()):
  x0,x1=int(x['Start_Timestamp']),int(x['End_Timestamp'])
  if x0>=b or x1<=a:continue
  x0,x1=max(a,x0),min(b,x1);ov=overlap(x0,x1,ts);v=apis[x['Function']];v[0]+=bool(ov);v[1]+=ov;v[2]+=ov==0;v[3]+=x1-x0-ov
 c['phase_partition']={'scope':'target gathered-step marker vs outside; outside includes draft plus other host/rollback work, not pure MTP','target_marker_count':len(ts),'target_marker_ms_per_round':union_ns(ts)/n/1e6,'kernel':dict(g),'apis':dict(apis),'explicit_hc_kernels':dict(hc)}
(r/'system-analysis-independent.json').write_text(json.dumps(j,indent=2)+'\n')
