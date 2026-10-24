import sys,pathlib,json,sqlite3,tempfile,collections,bisect
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from analyze_profile import load,union_ns,probe_clock
from analyze_kernel_profile import summaries,match_summary,window
r=pathlib.Path(sys.argv[1]);j=json.loads((r/'results.json').read_text());assert probe_clock(json.loads((r/'clock-probe.json').read_text())['samples'])=='monotonic_ns'
out={'clock':'CLOCK_MONOTONIC independently bracketed','scope':'instrumented selected decode only; GPU uncovered is not removable CPU time','cases':[]}
with tempfile.TemporaryDirectory() as td:
 db=sqlite3.connect(td+'/trace.db');load(db,'kernel',r/'profile/server_kernel_trace.csv');load(db,'api',r/'profile/server_hip_api_trace.csv');load(db,'marker',r/'profile/server_marker_api_trace.csv')
 db.execute('CREATE TABLE api_unique AS SELECT cid,MIN(a) a,MAX(b) b,MIN(name) name,COUNT(*) n FROM api GROUP BY cid');db.execute('CREATE INDEX api_unique_cid ON api_unique(cid)')
 records=summaries((r/'gdb.log').read_text())
 for c,q in zip(j['cases'],j['requests']):
  s=match_summary(c,q,records)
  if not s:continue
  a,b=s['begin_monotonic_ns'],s['end_monotonic_ns'];steps=s['steps']
  w=window(db,a,b,35)
  kernels=list(db.execute('SELECT MAX(a,?),MIN(b,?),name,cid FROM kernel WHERE a<? AND b>? ORDER BY a',(a,b,b,a)))
  merged=[]
  for x,y,*_ in kernels:
   if merged and x<=merged[-1][1]:merged[-1][1]=max(y,merged[-1][1])
   else:merged.append([x,y])
  starts=[x[0] for x in merged]
  def gpu_overlap(x,y):
   i=max(0,bisect.bisect_right(starts,x)-1);n=0
   while i<len(merged) and merged[i][0]<y:
    n+=max(0,min(y,merged[i][1])-max(x,merged[i][0]));i+=1
   return n
  groups=collections.defaultdict(lambda:dict(count=0,sum_ns=0,gpu_uncovered_overlap_sum_ns=0,threads=set()))
  api=list(db.execute('SELECT MAX(a,?),MIN(b,?),name,tid FROM api WHERE a<? AND b>? ORDER BY a',(a,b,b,a)))
  for x,y,n,t in api:
   g=groups[n];g['count']+=1;g['sum_ns']+=y-x;g['gpu_uncovered_overlap_sum_ns']+=y-x-gpu_overlap(x,y);g['threads'].add(t)
  routes=collections.defaultdict(lambda:dict(count=0,summed_kernel_ns=0))
  for name,n,d in db.execute('SELECT COALESCE(u.name,"missing_or_ambiguous"),COUNT(*),SUM(MIN(k.b,?)-MAX(k.a,?)) FROM kernel k LEFT JOIN api_unique u ON u.cid=k.cid AND u.n=1 WHERE k.a<? AND k.b>? GROUP BY u.name',(b,a,b,a)):
   routes[name]={'count':n,'summed_kernel_ns':d}
  out['cases'].append({'name':c['name'],'summary':s,'kernel':w,'api_union_ns':union_ns((x,y) for x,y,_,_ in api),'api_duration_sum_ns':sum(y-x for x,y,_,_ in api),'top_api':[{**v,'name':k,'threads':sorted(v['threads'])} for k,v in sorted(groups.items(),key=lambda z:z[1]['sum_ns'],reverse=True)],'kernel_dispatch_api_route':routes})
(r/'system-analysis-independent.json').write_text(json.dumps(out,indent=2)+'\n')
