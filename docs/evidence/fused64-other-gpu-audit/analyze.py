#!/usr/bin/env python3
import csv,json,pathlib,collections,hashlib,importlib.util
root=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-fused64-marker-profile-v1');out=pathlib.Path(__file__).resolve().parent
analysis=json.loads((root/'analysis.json').read_text());a,b=analysis['begin_ns'],analysis['end_ns']
# Same ordered classifier as the finalized parent analyzer, imported without executing it.
s=(root/'analyze.py').read_text();ns={};exec('import re\n'+s[s.index('def family(n):'):s.index('events=[];')],ns)
families={'copy_fill','conversion','hyperconnections','normalization','rope','selection','other_unclassified'}
rows=collections.defaultdict(lambda:[0,0]);shape=collections.defaultdict(lambda:[0,0])
with (root/'sdk/cohort-prefill128k4_kernel_trace.csv').open()as f:
 for r in csv.DictReader(f):
  x=max(a,int(r['Start_Timestamp']));y=min(b,int(r['End_Timestamp']));n=r['Kernel_Name'];family=ns['family'](n)
  if x>=y or family not in families:continue
  rows[(family,n)][0]+=1;rows[(family,n)][1]+=y-x
  grid=r.get('Grid_Size',r.get('Grid','unknown'));shape[(n,grid)][0]+=1;shape[(n,grid)][1]+=y-x
result={'source':str(root),'analysis_sha256':hashlib.sha256((root/'analysis.json').read_bytes()).hexdigest(),'scope':[a,b],'wall_s':analysis['wall_s'],'target_s':524288/1000,'families':{k:analysis['families'][k] for k in sorted(families)},'kernels':[{'family':k[0],'name':k[1],'count':v[0],'sum_s':v[1]/1e9}for k,v in sorted(rows.items(),key=lambda x:-x[1][1])]}
result['other_sum_s']=sum(v[1]for v in rows.values())/1e9
result['closure_s']=result['other_sum_s']-sum(x['sum_s']for x in result['families'].values())
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print('Other GPU',result['other_sum_s'],'closure',result['closure_s']);
for r in result['kernels'][:25]:print(round(r['sum_s'],6),r['count'],r['name'][:120])
