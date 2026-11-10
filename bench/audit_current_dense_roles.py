#!/usr/bin/env python3
"""One-pass complete dense grid/phase census; useful FLOPs remain source-plan scope."""
import bisect,collections,csv,hashlib,json,pathlib,re,argparse
p=argparse.ArgumentParser();p.add_argument("artifact",type=pathlib.Path);p.add_argument("--output",type=pathlib.Path,required=True)
p.add_argument("--snapshot-receipt", default="baseline-snapshot-receipt.json",
               help="Snapshot receipt basename within the artifact (resumed runs use snapshot-receipt.json)")
args=p.parse_args()
if pathlib.Path(args.snapshot_receipt).name != args.snapshot_receipt:
 p.error("--snapshot-receipt must be a basename within the artifact")
if not (args.artifact / args.snapshot_receipt).is_file():
 p.error("Snapshot receipt is missing; select the actual artifact receipt explicitly")
repo=pathlib.Path(__file__).resolve().parents[1];p=args.artifact;out=args.output;out.parent.mkdir(parents=True,exist_ok=True);analysis=json.loads((p/'correlated-analysis.json').read_text());lo,hi=analysis['window']['start_ns'],analysis['window']['end_ns'];phases=collections.defaultdict(list)
assert json.loads((p/'launcher-result.json').read_text())['returncode']==0 and json.loads((p/'control-result.json').read_text())['returncode']==0
marker=next((p/'sdk').glob('*marker_api_trace.csv'));kernel=next((p/'sdk').glob('*kernel_trace.csv'));before={str(f):(f.stat().st_size,f.stat().st_mtime_ns)for f in [marker,kernel]}
for r in csv.DictReader(marker.open()):
 if r['Function'].startswith(('ds4.cohort.prepare_member ','ds4.cohort.packed_compute ')):
  phases[r['Thread_Id']].append((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Function']))
for k in phases:phases[k].sort()
starts={k:[x[0]for x in v]for k,v in phases.items()};groups=collections.defaultdict(lambda:{'count':0,'ns':0,'phase_counts':collections.Counter(),'grids':collections.Counter()});unassigned=collections.Counter();total=ns=0;examples={}
for r in csv.DictReader(kernel.open()):
 a=max(lo,int(r['Start_Timestamp']));b=min(hi,int(r['End_Timestamp']));n=r['Kernel_Name']
 if a>=b or not re.search(r'Cijk_|Tensile|gemm',n,re.I):continue
 total+=1;ns+=b-a;x=int(r['Grid_Size_X']);wg=int(r['Workgroup_Size_X']);phase='outside_cohort';key=r['Thread_Id']
 if key in starts:
  i=bisect.bisect_right(starts[key],a)-1
  if i>=0:
   pa,pb,pn=phases[key][i]
   if pa<=a and b<=pb:phase='packed'if'packed_compute'in pn else'prepare'
 tag=n.split('_MT')[0]if'_MT'in n else n
 if '_BBS_'in n:
  role={1024:'output_A_8groups',32768:'Q_B',2304:'shared_gate_up',25600:'Engram_KV',1280:'Q_A',512:'attention_KV_and_compressors',384:'router',128:'indexer_key_and_scalar_projection'}.get(x,'unresolved_BF16')
  if x==5120:role='shared_down'if phase=='packed'else'output_B'if phase=='prepare'else'outputB_or_sharedDown_unassigned'
 elif '_BSS_'in n and x==16384:role='indexer_query_BF16_to_F32'
 elif '_SB_'in n and x==256 and wg==256:role='HC_true_F32'
 else:role='tiny_trueF32_unresolved'
 z=groups[role];z['count']+=1;z['ns']+=b-a;z['phase_counts'][phase]+=1;z['grids'][f'{x}x{r["Grid_Size_Y"]}x{r["Grid_Size_Z"]}/WG{wg}']+=1
 examples.setdefault(role,{'dispatch':r['Dispatch_Id'],'kernel':n,'hostthread':key,'phase':phase});
 if phase=='outside_cohort':unassigned[role]+=1
expected=analysis['family']['dense_GEMM'];assert total==expected['calls'] and ns==expected['summed_ns']
rows=[]
for role,z in sorted(groups.items(),key=lambda kv:kv[1]['ns'],reverse=True):
 rows.append({'role':role,'count':z['count'],'seconds':z['ns']/1e9,'phase_counts':dict(z['phase_counts']),'grids':dict(z['grids']),'example':examples[role]})
assert all((f.stat().st_size,f.stat().st_mtime_ns)==before[str(f)]for f in [marker,kernel])
receipt={'artifact':str(p),'dense_count':total,'dense_seconds':ns/1e9,'closed_exactly_to_current_correlated_analysis':True,'rows':rows,'outside_phase_counts':dict(unassigned),'scope':'Current finalized HTTP-clipped dense census. Exact frozen source/precision/grid plus same-host-thread complete execution phase. OutputB/sharedDown separated only where phase fully contains execution; ambiguous calls retained. No FLOP proxy, power normalization or old-time scaling.','hashes':{name:hashlib.sha256((p/name).read_bytes()).hexdigest()for name in ['correlated-analysis.json',args.snapshot_receipt]},'CSV_sizes_mtimes':before};out.write_text(json.dumps(receipt,indent=2)+'\n');print('\n'.join(f'{r["role"]}: {r["count"]} / {r["seconds"]:.6f}s'for r in rows));print('outsidephase',dict(unassigned));print('CLOSURE',total,ns)
