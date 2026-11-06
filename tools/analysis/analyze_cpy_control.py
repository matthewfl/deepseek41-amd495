#!/usr/bin/env python3
import pathlib,json,csv,re,statistics,sys
p=pathlib.Path(sys.argv[1]);out={}
for owner in ['native','mapped']:
 out[owner]={}
 for mode in ['baseline','candidate']:
  name=owner+'-'+mode;t=(p/(name+'.log')).read_text();assert'PASS all copies/fallbacks and complete physical refund'in t and'exited normally'in t
  times=[float(x)for x in re.findall(r'COPY_TIME .*?wall_ms=([\d.e+-]+)',t)];assert len(times)==3;d=p/name;markers=list(csv.DictReader(open(d/(name+'_marker_api_trace.csv'))));windows=[]
  for m in markers:
   s,e=int(m['Start_Timestamp']),int(m['End_Timestamp']);api=[r for r in csv.DictReader(open(d/(name+'_hip_api_trace.csv')))if s<=int(r['Start_Timestamp'])<e and'Memcpy'in r['Function']];k=[r for r in csv.DictReader(open(d/(name+'_kernel_trace.csv')))if s<=int(r['Start_Timestamp'])<e];windows.append({'copy_api_ms':[(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e6 for r in api],'kernels':[{'name':r['Kernel_Name'],'ms':(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e6}for r in k]})
  if mode=='candidate':assert all(not w['copy_api_ms'] and len(w['kernels'])==1 and'cpy_aligned_uint4'in w['kernels'][0]['name']for w in windows);assert'PASS capture three exact replays'in t
  out[owner][mode]={'synchronized_copy_ms':times,'median_ms':statistics.median(times),'trace_windows':windows,'full_copy_and_source_exact':True,'owner_receipts':[x for x in t.splitlines()if'OWNER'in x and'score_shape_CONT'in x]}
whole=[]
for f in sorted(p.glob('whole-*.log')):
 t=f.read_text();assert'PASS all graph selections/source immutability/capture replays'in t and'exited normally'in t;rows=[]
 for m in re.finditer(r'TIME mapped=(\d) arm=(\w+).*?GPU_ms=([\d.e+-]+) CPU_wall_ms=([\d.e+-]+)',t):rows.append({'mapped':bool(int(m[1])),'arm':m[2],'gpu_ms':float(m[3]),'wall_ms':float(m[4])})
 assert len(rows)==16;whole.append({'file':f.name,'mode':'candidate'if'candidate'in f.name else'baseline','rows':rows})
out['whole_fixture_ABBA']=whole
out['whole_pooled_median_wall_ms']={str(mapped):{mode:{arm:statistics.median([r['wall_ms']for run in whole if run['mode']==mode for r in run['rows']if r['mapped']==mapped and r['arm']==arm])for arm in ['cont','direct']}for mode in ['baseline','candidate']}for mapped in [False,True]}
print(json.dumps(out,indent=2))
