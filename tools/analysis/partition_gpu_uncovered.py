import argparse,pathlib,json,csv,re,collections,bisect,importlib.util,array,hashlib
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);args=p.parse_args();r=args.artifact;a=json.load(open(r/'band-analysis.json'));start,end=a['begin_ns'],a['end_ns']
spec=importlib.util.spec_from_file_location('bands',r/'analyze_bands.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
markers=[];counts=collections.Counter();threads=set()
with next((r/'sdk').glob('*marker_api_trace.csv')).open() as f:
 for z in csv.DictReader(f):
  m=re.match(r'ds4\.cohort\.([a-z_]+)(?: |$)',z['Function']);s,e=int(z['Start_Timestamp']),int(z['End_Timestamp'])
  if not m or m[1] not in mod.PHASES or e<=start or s>=end:continue
  d={k:int(v)for k,v in re.findall(r'\b(work_id|layer_begin|tokens|expert)=(-?\d+)',z['Function'])};phase=m[1];threads.add(z['Thread_Id']);counts[phase]+=1
  markers.append(dict(s=max(s,start),e=min(e,end),phase=phase,rank=mod.PHASES[phase],band=d['work_id'],layer=d.get('layer_begin',-1),member=d.get('expert',-1)))
assert len(threads)==1;parts,_,ties=mod.partitions(markers,start,end);assert ties==0
names=[];ids={};kernels=[]
with next((r/'sdk').glob('*kernel_trace.csv')).open() as f:
 for z in csv.DictReader(f):
  s,e=int(z['Start_Timestamp']),int(z['End_Timestamp'])
  if e<=start or s>=end:continue
  n=z['Kernel_Name']
  if n not in ids:ids[n]=len(names);names.append(n)
  kernels.append((max(start,s),min(end,e),ids[n],int(z['Dispatch_Id'])))
kernels.sort();unions=[];holes=[];cursor=start;prev=None
for k in kernels:
 s,e,n,d=k
 if s>cursor:holes.append((cursor,s,prev,k))
 if s>cursor or not unions:unions.append([s,e])
 else:unions[-1][1]=max(unions[-1][1],e)
 if e>cursor:cursor=e;prev=k
if cursor<end:holes.append((cursor,end,prev,None))
ustarts=[x[0]for x in unions];uends=[x[1]for x in unions];stats={};pop=collections.defaultdict(list);largest=[];pair=collections.defaultdict(lambda:[0,0]);i=0
for hs,he,prev,nxt in holes:
 while i<len(parts) and parts[i][1]<=hs:i+=1
 j=i
 while j<len(parts) and parts[j][0]<he:
  ps,pe,phase,band,layer,member=parts[j];s,e=max(ps,hs),min(pe,he)
  if s<e:
   k=bisect.bisect_right(uends,ps);first=unions[k][0]if k<len(unions) and unions[k][0]<pe else None
   l=bisect.bisect_left(ustarts,pe)-1;last=unions[l][1]if l>=0 and unions[l][1]>ps else None
   pos='no_kernel'if first is None else 'before_first_kernel'if e<=first else 'after_last_kernel'if s>=last else 'between_kernels'
   key=(phase,pos);pop[key].append(e-s);pair[(phase,mod.family(names[prev[2]])if prev else 'START',mod.family(names[nxt[2]])if nxt else 'END')][0]+=e-s;pair[(phase,mod.family(names[prev[2]])if prev else 'START',mod.family(names[nxt[2]])if nxt else 'END')][1]+=1
   largest.append(dict(start_ns=s,end_ns=e,duration_ns=e-s,whole_gap_ns=he-hs,phase=phase,position=pos,band=band,layer=layer,member=member,previous_dispatch=prev[3]if prev else None,next_dispatch=nxt[3]if nxt else None,previous_kernel=names[prev[2]]if prev else None,next_kernel=names[nxt[2]]if nxt else None))
  j+=1
for (phase,pos),v in pop.items():
 v.sort();stats.setdefault(phase,{})[pos]={'pieces':len(v),'seconds':sum(v)/1e9,'median_us':v[len(v)//2]/1e3,'p95_us':v[int((len(v)-1)*.95)]/1e3,'max_ms':v[-1]/1e6,'over_1ms_seconds':sum(x for x in v if x>=1000000)/1e9,'over_10ms_seconds':sum(x for x in v if x>=10000000)/1e9}
total=sum(x['duration_ns']for x in largest);assert total==a['outside_gpu_union_ns'];totals={k:sum(v['seconds']for v in z.values())for k,z in stats.items()}
for k,v in a['phases'].items():assert abs(totals.get(k,0)-(v['host_exclusive_ns']-v['gpu_union_ns'])/1e9)<1e-8
result={'scope':'global GPU-kernel-union complement partitioned by disjoint actual marker leaves; not CPU idle or criticalpath attribution','artifact':str(r),'input_analysis_sha256':hashlib.sha256((r/'band-analysis.json').read_bytes()).hexdigest(),'begin_ns':start,'end_ns':end,'uncovered_ns':total,'kernel_count':len(kernels),'global_gap_count':len(holes),'marker_counts':dict(counts),'phase_seconds':totals,'phase_position_populations':stats,'largest_hole_pieces':sorted(largest,key=lambda x:x['duration_ns'],reverse=True)[:100],'specific_neighbor_populations':[], 'phase_neighbor_family_populations':[{'phase':p,'previous_family':b,'next_family':c,'seconds':v[0]/1e9,'pieces':v[1]}for (p,b,c),v in sorted(pair.items(),key=lambda x:x[1][0],reverse=True)],'closure':{'total_matches_global_uncovered':True,'perphase_matches_host_minus_union':True,'nested_overlap_events':ties,'owner_hostthreads':list(threads)},'limitations':['Kernel intervals exclude DMA/copies not launched as kernels, host APIs, queue submission, waits, graph building, I/O and profiler overhead.','Temporal enclosing phase and neighboring kernel families do not establish CPU cause or removability.','Phase-crossing global gaps are split; piece counts must not be added as independent global gaps.']}
specific=collections.defaultdict(lambda:dict(seconds=0,pieces=0,examples=[]))
for h in largest:
 key=(h['phase'],h['previous_kernel'],h['next_kernel']);z=specific[key];z['seconds']+=h['duration_ns']/1e9;z['pieces']+=1;z['examples'].append(h)
 if len(z['examples'])>3:z['examples'].sort(key=lambda x:x['duration_ns'],reverse=True);z['examples']=z['examples'][:3]
result['specific_neighbor_populations']=[dict(phase=p,previous_kernel=pr,next_kernel=nx,**z)for (p,pr,nx),z in sorted(specific.items(),key=lambda x:x[1]['seconds'],reverse=True)[:30]]
args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'uncovered_s':total/1e9,'phase_seconds':totals,'positions':stats,'top10':result['largest_hole_pieces'][:10]},indent=2))
