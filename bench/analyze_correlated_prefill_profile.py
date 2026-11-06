#!/usr/bin/env python3
"""Finalized HTTP-window kernel/HIP/ROCTX attribution; no device interaction.

Reuses analyze_prefill_bands for interval partitions/unions. HIP correlation
ownership is distinct from temporal stage intersections and hardware activity.
"""
import argparse,bisect,collections,csv,hashlib,json,os,pathlib,re,sqlite3,tempfile
import analyze_prefill_bands as bands
from analyze_cohort_phase_markers import exclusive_segments
from analyze_cpu_hip_gaps import api_class
OLD_FAMILY=bands.family
RULES=[('compact_GU',r'mmb_iq2_selector_routed_glu_kernel|mmb_routed_glu_kernel'),('compact_down',r'mmb_routed_kernel'),('native_GU',r'ds41_bulk_native_gate_up'),('native_down',r'ds41_bulk_native_project<\s*2\b'),('native_FFN_prep',r'ds41_bulk_native_hidden'),('routed_FFN_prep',r'ds41_bulk_input|mmb_build_desc|mm_ids'),('routed_FFN_combine',r'ds41_bulk_combine'),('HC',r'hc_|hc_boundary|stagger')]
def family(name):
 for label,pat in RULES:
  if re.search(pat,name,re.I):return label
 f=OLD_FAMILY(name);return 'UNKNOWN'if f=='other_unclassified'else f

def csvpath(root,kind,required=True):
 paths=list((root/'sdk').glob('*_'+kind+'_trace.csv'))
 if len(paths)!=1:
  if not required and not paths:return None
  raise ValueError(f'require exactly one {kind} CSV, found {paths}')
 return paths[0]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while b:=f.read(1<<20):h.update(b)
 return h.hexdigest()
def run(a):
 root=a.artifact.resolve()
 # Check terminal before stat/read/parse of ANY SDK CSV; never live-file polling.
 for name in ['launcher-result.json','control-result.json']:
  p=root/name
  if not p.exists()or json.loads(p.read_text()).get('returncode')!=0:raise ValueError('refuse nonterminal/failed artifact: '+name)
 streams=[json.loads(p.read_text())for p in sorted((root/a.control).glob('stream-*.json'))]
 if len(streams)!=4:raise ValueError('require four completed HTTP request records')
 summary=json.loads((root/a.control/'summary.json').read_text());expected=a.context_tokens
 if not(summary.get('accepted')and summary.get('all_prompts_fresh')and summary.get('streams')==4 and summary.get('context_tokens')==expected):raise ValueError('workload summary not accepted/fresh expected4xcontext')
 for req in streams:
  if req.get('actual_prompt_tokens')!=expected or req.get('cached_prefix_tokens')!=0 or req.get('uncached_prompt')is not True:raise ValueError('request is not actual expectedcontext zero-cache')
  if not req.get('cold_prefill_sample_complete'):raise ValueError('incomplete prefill sample')
 if len({x.get('response_id')for x in streams})!=4:raise ValueError('duplicate/missing request identities')
 if {x.get('response_id')for x in summary['results']}!={x.get('response_id')for x in streams}:raise ValueError('summary/request identity mismatch')
 if summary['prefill_cached_tokens']!=0 or summary['prefill_fresh_tokens']!=sum(x['prefilled_tokens']for x in streams):raise ValueError('fresh/cached count closure failed')
 workload={'expected_context_tokens':expected,'actual_context_tokens':summary['context_tokens'],'streams':summary['streams'],'accepted':summary['accepted'],'all_prompts_fresh':summary['all_prompts_fresh'],'prefill_fresh_tokens':summary['prefill_fresh_tokens'],'prefill_cached_tokens':summary['prefill_cached_tokens'],'reported_fresh_TPS':summary.get('aggregate_fresh_prefill_tokens_per_s'),'requests':[{k:x.get(k)for k in ['response_id','actual_prompt_tokens','prefilled_tokens','cached_prefix_tokens','cold_prefill_sample_complete','request_started_monotonic','time_to_first_token_s']}for x in streams]}

 clocks=[json.loads((root/n).read_text())for n in ['query-clock-before.json','query-clock-after.json']];offset=sum(c['offset_ns']for c in clocks)//2;uncertainty=max(c['error_ns']for c in clocks)+abs(clocks[0]['offset_ns']-clocks[1]['offset_ns'])//2
 lo=int(min(s['request_started_monotonic']for s in streams)*1e9)+offset;hi=int(max(s['request_started_monotonic']+s['time_to_first_token_s']for s in streams)*1e9)+offset;assert hi>lo
 files={k:csvpath(root,k)for k in ['marker_api','kernel','hip_api']};before={str(p):(p.stat().st_size,p.stat().st_mtime_ns)for p in files.values()}
 markers=[];allranges=collections.defaultdict(list);owners=set();pids=set()
 for s,e,row in bands.readcsv(files['marker_api']):
  if e<=lo or s>=hi:continue
  name=row['Function'];tid=row['Thread_Id'];fields={k:int(v)for k,v in re.findall(r'\b(work_id|layer_begin|tokens|expert)=(-?\d+)',name)}
  if name.startswith('ds4.')and e>s:allranges[tid].append({'a':s,'b':e,'scope':name.split(' ',1)[0]})
  m=re.match(r'ds4\.cohort\.([a-z_]+)(?: |$)',name)
  if not m or m[1]not in bands.PHASES:continue
  if 'work_id'not in fields:raise ValueError('cohort range lacks work_id')
  owners.add(tid);pids.add(row['Process_Id']);markers.append(dict(s=max(lo,s),e=min(hi,e),phase=m[1],rank=bands.PHASES[m[1]],band=fields['work_id'],layer=fields.get('layer_begin',-1),member=fields.get('expert',-1)))
 if len(owners)!=1 or len(pids)!=1:raise ValueError('correlation requires uniquely authenticated cohort owner PID/TID')
 owner=next(iter(owners));pid=next(iter(pids));native_pid=json.loads((root/'control-result.json').read_text()).get('native_pid')
 if native_pid is None or str(native_pid)!=pid:raise ValueError('controller native_pid does not match unique cohort marker PID')
 parts,_,ties=bands.partitions(markers,lo,hi);starts=[p[0]for p in parts]
 leaves={t:exclusive_segments(v)for t,v in allranges.items()};leafstarts={t:[x for x,y,r in v]for t,v in leaves.items()}
 def phase_at(t):
  if not(lo<=t<hi):return ('outside_HTTP',-1,-1,-1)
  p=parts[max(0,bisect.bisect_right(starts,t)-1)];return tuple(p[2:])
 def leaf_at(tid,t):
  v=leaves.get(tid,[]);ss=leafstarts.get(tid,[]);i=bisect.bisect_right(ss,t)-1
  return v[i][2]['scope']if i>=0 and v[i][0]<=t<v[i][1]else 'NO_DS4_RANGE'
 # Existing disk-backed analysis remains authoritative for disjoint temporal
 # stage closure. Parent/child ranges are not summed as independent budgets.
 a.output.parent.mkdir(parents=True,exist_ok=True);temporal=a.output.with_suffix('.temporal.json');bands.family=family
 bands.run(argparse.Namespace(artifact=root,output=temporal,control=a.control,positions=a.positions,allow_incomplete=False));tempresult=json.loads(temporal.read_text())
 groups={};unions=bands.Unions();status=collections.Counter();api_counts=collections.Counter();api_intervals=collections.defaultdict(list);kernel_count=0;unknown=collections.Counter();unknown_ns=collections.Counter();boundary_cross=0
 with tempfile.TemporaryDirectory(prefix='prefill-correlation-',dir=a.output.parent)as temp:
  db=sqlite3.connect(str(pathlib.Path(temp)/'join.sqlite'));db.execute('pragma temp_store=FILE');db.execute('create table hip(corr text,thread text,s integer,e integer,name text,phase text,band integer,layer integer,member integer,leaf text,status text)');batch=[]
  # Include prior APIs too: asynchronous launches can precede the HTTP clock
  # boundary. Correlate first, then clip kernel intervals to the request window.
  for s,e,row in bands.readcsv(files['hip_api']):
   if row['Process_Id']!=pid or s>=hi:continue
   tid=row['Thread_Id'];ph=phase_at(s)if tid==owner else('NON_COHORT_THREAD',-1,-1,-1);endph=phase_at(e-1)if tid==owner and e>s else ph;st='unique';leaf=leaf_at(tid,s)
   if ph!=endph:st='API_crosses_stage_boundary'
   if abs(s-lo)<=uncertainty or abs(s-hi)<=uncertainty:st='API_start_clock_boundary_uncertain'
   if hi>s and e>lo:
    api_counts[(api_class(row['Function']),row['Function'])]+=1;api_intervals[api_class(row['Function'])].append((max(lo,s),min(hi,e)))
   batch.append((row['Correlation_Id'],tid,s,e,row['Function'],*ph,leaf,st))
   if len(batch)>=4096:db.executemany('insert into hip values(?,?,?,?,?,?,?,?,?,?,?)',batch);batch=[]
  db.executemany('insert into hip values(?,?,?,?,?,?,?,?,?,?,?)',batch);db.execute('create index hipcorr on hip(corr)');db.commit()
  db.execute('create table hipkeys as select corr,count(*) n,min(rowid) rid from hip group by corr');db.execute('create unique index corrkeys on hipkeys(corr)');db.execute('create table kernels(s integer,e integer,f text,name text,corr text,dispatch text)');batch=[]
  for s,e,row in bands.readcsv(files['kernel']):
   s,e=max(lo,s),min(hi,e)
   if s>=e:continue
   f=family(row['Kernel_Name']);batch.append((s,e,f,row['Kernel_Name'],row['Correlation_Id'],row['Dispatch_Id']));kernel_count+=1
   if f=='UNKNOWN':unknown[row['Kernel_Name']]+=1;unknown_ns[row['Kernel_Name']]+=e-s
   if len(batch)>=4096:db.executemany('insert into kernels values(?,?,?,?,?,?)',batch);batch=[]
  db.executemany('insert into kernels values(?,?,?,?,?,?)',batch);db.commit()
  query='select k.s,k.e,k.f,k.corr,k.dispatch,h.name,h.thread,h.phase,h.band,h.layer,h.member,h.leaf,h.status,x.n from kernels k left join hipkeys x on x.corr=k.corr left join hip h on h.rowid=x.rid order by k.s,k.e'
  for s,e,f,corr,dispatch,api,tid,phase,band,layer,member,leaf,st,n in db.execute(query):
   match='unmatched_HIP_correlation'if n is None else'ambiguous_HIP_correlation'if n!=1 else st;status[match]+=1
   if n!=1:phase,band,layer,member,leaf='UNASSIGNED_CORRELATION',-1,-1,-1,'UNKNOWN'
   elif st!='unique':phase,band,layer,member='UNASSIGNED_'+st,-1,-1,-1
   if n==1 and phase_at(s)!=(phase,band,layer,member):boundary_cross+=1
   for key in [('whole',),('family',f),('status',match),('launch_phase',phase),('phase_family',phase,f),('band_layer_member',phase,band,layer,member),('most_specific_scope',leaf)]:
    z=groups.setdefault(key,{'calls':0,'summed_ns':0});z['calls']+=1;z['summed_ns']+=e-s;unions.add(key,s,e)
  db.close()
 totals=unions.totals()
 def stat(key):
  z=dict(groups[key]);z['union_ns']=totals[key];z['summed_fraction_HTTP']=z['summed_ns']/(hi-lo);z['union_fraction_HTTP']=z['union_ns']/(hi-lo);return z
 result={'scope':'terminal HTTP request window; SDK instrumented attribution, not untraced performance','artifact':str(root),'window':{'start_ns':lo,'end_ns':hi,'wall_ns':hi-lo,'offset_ns':offset,'clock_boundary_uncertainty_ns':uncertainty,'definition':'earliest request_started_monotonic to latest request start+TTFT, converted by bracketed CLOCK_BOOTTIME offset'},'workload':workload,'native_PID':pid,'controller_PID_verified':True,'cohort_owner_TID':owner,'kernel_count':kernel_count,'kernel_intervals':stat(('whole',)),'outside_recorded_kernel_union_ns':hi-lo-totals[('whole',)],'family':{k[1]:stat(k)for k in groups if k[0]=='family'},'launch_phase':{k[1]:stat(k)for k in groups if k[0]=='launch_phase'},'phase_family':[dict(phase=k[1],family=k[2],**stat(k))for k in groups if k[0]=='phase_family'],'band_layer_member':[dict(phase=k[1],band=k[2],layer=k[3],member=k[4],**stat(k))for k in groups if k[0]=='band_layer_member'],'most_specific_ROCTX_scope':{k[1]:stat(k)for k in groups if k[0]=='most_specific_scope'},'correlation_status':dict(status),'correlation_status_time':{k[1]:stat(k)for k in groups if k[0]=='status'},'kernel_time_start_vs_launch_owner_mismatch_calls':boundary_cross,'UNKNOWN_symbols':[{'name':n,'calls':unknown[n],'summed_ns':unknown_ns[n]}for n in sorted(unknown,key=lambda n:unknown_ns[n],reverse=True)],'HIP_API':{'calls_by_function':[{'class':cl,'function':fn,'calls':n}for(cl,fn),n in api_counts.items()],'union_ns_by_class':{}},'temporal_stage_report':str(temporal),'temporal_closure':tempresult['closure'],'source_scope':['Kernel correlation uses native PID from unique cohort markers because kernel CSV lacks Process_Id; HIP correlation must be unique within that PID.','Launch ownership uses HIP API interval wholly inside one exclusive cohort segment; cross-boundary or ambiguous mappings stay UNASSIGNED.','most_specific_ROCTX_scope is independent nested leaf attribution, not an additive parent+child budget.','Each dispatch counted once per report grouping. Family and launch-phase unions can overlap; sums are not global busy or critical path.','Kernel union includes only traced kernels, not SDMA or physical utilization. Uncovered wall is not automatically CPU or removable time.','No DDR bandwidth/FLOPs estimates, hardware roof, old-time scaling or serving speedup projection.','Per-band markers report actual observations; do not assume forty active layers/four members/effective rows.']}
 for cl,intervals in api_intervals.items():
  u=bands.Unions()
  for s,e in sorted(intervals):u.add('x',s,e)
  result['HIP_API']['union_ns_by_class'][cl]=u.totals().get('x',0)
 assert kernel_count==tempresult['kernel_count'];assert totals[('whole',)]==tempresult['gpu_union_ns'];assert sum(status.values())==kernel_count;assert sum(z['calls']for k,z in groups.items()if k[0]=='family')==kernel_count
 assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns)for p in files.values()},'CSV changed while reading'
 result['inputs']={str(p):{'bytes':p.stat().st_size,'sha256':digest(p)}for p in files.values()};result['metadata_hashes']={str(f):digest(f)for f in [root/'control-result.json',root/'launcher-result.json',root/a.control/'summary.json',root/'query-clock-before.json',root/'query-clock-after.json',*sorted((root/a.control).glob('stream-*.json'))]};result['parser_sha256']=digest(pathlib.Path(__file__));a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--control',default='control128k');p.add_argument('--context-tokens',type=int,default=131072);p.add_argument('--positions',nargs='+',type=int,default=[0,65536,126976,129024]);a=p.parse_args();run(a)
