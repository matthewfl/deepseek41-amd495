#!/usr/bin/env python3
"""One-pass complete dense grid/phase census; useful FLOPs remain source-plan scope."""
import bisect,collections,csv,hashlib,json,pathlib,re
repo=pathlib.Path(__file__).resolve().parents[1];p=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-prefetch-copies-marker-profile-v1');out=repo/'docs/evidence/latest-dense-role-census';out.mkdir(parents=True,exist_ok=True);analysis=json.loads((p/'analysis.json').read_text());lo,hi=analysis['begin_ns'],analysis['end_ns'];phases=collections.defaultdict(list)
for r in csv.DictReader((p/'sdk/cohort-prefill128k4_marker_api_trace.csv').open()):
 if r['Function'].startswith(('ds4.cohort.prepare_member ','ds4.cohort.packed_compute ')):
  phases[r['Thread_Id']].append((int(r['Start_Timestamp']),int(r['End_Timestamp']),r['Function']))
for k in phases:phases[k].sort()
starts={k:[x[0]for x in v]for k,v in phases.items()};groups=collections.defaultdict(lambda:{'count':0,'ns':0,'phase_counts':collections.Counter(),'grids':collections.Counter()});unassigned=collections.Counter();total=ns=0;examples={}
for r in csv.DictReader((p/'sdk/cohort-prefill128k4_kernel_trace.csv').open()):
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
expected=analysis['families']['dense_GEMM'];assert total==expected['count'] and abs(ns/1e9-expected['sum_s'])<1e-8
budget=json.loads((repo/'docs/evidence/prefill-dot-budget/estimate.json').read_text())['roles'];bindings={'Q_A':['attn_q_a'],'Q_B':['attn_q_b'],'output_A_8groups':['attn_output_a'],'output_B':['attn_output_b'],'shared_gate_up':['ffn_gate_shexp','ffn_up_shexp'],'shared_down':['ffn_down_shexp'],'Engram_KV':['engram_kv'],'HC_true_F32':['hc_attn_fn','hc_ffn_fn'],'attention_KV_and_compressors':['attn_kv','attn_compressor_kv','attn_compressor_gate'],'router':['ffn_gate_inp'],'indexer_query_BF16_to_F32':['indexer.attn_q_b'],'indexer_key_and_scalar_projection':['indexer.attn_k','indexer.proj']};rows=[]
for role,z in sorted(groups.items(),key=lambda kv:kv[1]['ns'],reverse=True):
 flops=sum(budget[k]['flops']for k in bindings.get(role,[]))*4 if role in bindings else None
 rows.append({'role':role,'count':z['count'],'seconds':z['ns']/1e9,'source_plan_prefill_useful_FLOPs':flops,'source_plan_TFps_proxy':flops/z['ns']/1000 if flops else None,'phase_counts':dict(z['phase_counts']),'grids':dict(z['grids']),'example':examples[role]})
receipt={'artifact':str(p),'dense_count':total,'dense_seconds':ns/1e9,'closed_exactly_to_frozen_analysis':True,'rows':rows,'outside_phase_counts':dict(unassigned),'scope':'Full HTTPclipped dense kernel census. Roles from exactsource/precision/grid+samehostthread completecohortphase; outputB/sharedDown distinguished byphase. UsefulFLOPs are fourstream prefix131071 sourceplan, exclude final1token/vocab and not perdispatch argument tracing; rate is explicitly a proxy. KV/compressor and smallindexer roles remain grouped to avoid falsefine attribution.','hashes':{name:hashlib.sha256((p/name).read_bytes()).hexdigest()for name in ['analysis.json','snapshot-receipt.json']}};(out/'census.json').write_text(json.dumps(receipt,indent=2)+'\n');print('\n'.join(f'{r["role"]}: {r["count"]} / {r["seconds"]:.6f}s / {r["source_plan_TFps_proxy"]}'for r in rows));print('outsidephase',dict(unassigned))
