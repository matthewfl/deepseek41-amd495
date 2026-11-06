#!/usr/bin/env python3
import pathlib,json,csv,re,statistics,sys
p=pathlib.Path(sys.argv[1]);out={}
for arm in ['native','mapped']:
 groups={}
 for mode in ['baseline','candidate']:
  groups[mode]=[]
  for f in sorted(p.glob(f'abba-{arm}-*-{mode}.log')):
   s=f.read_text();assert'PASS physical refund'in s and'exited normally'in s;v=[float(x)for x in re.findall(r'wall_ms=([\d.e+-]+)',s)];assert len(v)==5;groups[mode].extend(v)
 d=p/('trace-'+arm);m=list(csv.DictReader(open(d/f'{arm}_marker_api_trace.csv')))[0];s,e=int(m['Start_Timestamp']),int(m['End_Timestamp']);rows=lambda kind:[r for r in csv.DictReader(open(d/f'{arm}_{kind}_trace.csv'))if s<=int(r['Start_Timestamp'])<e];assert not any('Memcpy'in r['Function']for r in rows('hip_api'));assert sum('concat_outer1_uint4'in r['Kernel_Name']for r in rows('kernel'))==3;assert 'PASS externally captured entire graph three replays bitwise'in(p/f'trace-{arm}.log').read_text()
 med={k:statistics.median(v)for k,v in groups.items()};out[arm]={'wall_ms':groups,'medians_ms':med,'speedup':med['baseline']/med['candidate'],'copy_api_count':0,'gpu_concat_count':3,'captured_replays_bitwise':3}
ks=list(csv.DictReader(open(p/'typed-trace/typed_kernel_trace.csv')));assert sum('concat_outer1_uint4'in r['Kernel_Name']for r in ks)==5
cases=[]
for mode in ['off','on']:
 t=(p/f'fallback-{mode}.log').read_text();assert'PASS all typed/fallback cases'in t and'exited normally'in t;cases.append(re.findall(r'^PASS (.+ bytes=\d+ hash=[0-9a-f]+)$',t,re.M))
assert cases[0]==cases[1]and len(cases[0])==10;out['typed_fallback_cases']=cases[0];out['typed_gpu_launches']=5
smoke=(p/'mixed-smoke.log').read_text();assert'STAGER_AUTHORITY members4 rows4102 layers2 committed_routes_exact=1 native_counts_exact=1 perrequest_journals_exact=1'in smoke;assert'CONCAT_PROVIDER peak=6034386944 used=0 physical=0 pending=0 capacity=17179869184'in smoke;assert'exited normally'in smoke;out['mixed_stager_smoke']='PASS prior OFF dump byte comparison in receipt.json'
print(json.dumps(out,indent=2))
