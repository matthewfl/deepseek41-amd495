#!/usr/bin/env python3
"""Offline exact-call-sequence attribution. Instrumented intervals are not benchmark rates."""
import argparse,csv,gzip,hashlib,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
def read(name):
 path=a.trace/name
 if not path.exists():path=Path(str(path)+'.gz')
 with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:return list(csv.DictReader(f))
def union(rows):
 result=[]
 for s,e in sorted((int(r['Start_Timestamp']),int(r['End_Timestamp'])) for r in rows):
  assert e>=s
  if result and s<=result[-1][1]:result[-1][1]=max(e,result[-1][1])
  else:result.append([s,e])
 return result
def length(u):return sum(e-s for s,e in u)
def intersection(u,v):
 out=[];i=j=0
 while i<len(u) and j<len(v):
  s=max(u[i][0],v[j][0]);e=min(u[i][1],v[j][1])
  if e>s:out.append([s,e])
  if u[i][1]<=v[j][1]:i+=1
  else:j+=1
 return out
def span(rows):return max(int(r['End_Timestamp']) for r in rows)-min(int(r['Start_Timestamp']) for r in rows)
def ms(ns):return ns/1e6
rows=read('overlap_kernel_trace.csv');log=(a.trace/'driver.log').read_text();assert 'PASS complete_packed_FFN_current_fused64_independent_1_and4_attention_packet_refund' in log
fs={r['Stream_Id'] for r in rows if 'ds41_capture_prefill_slice' in r['Kernel_Name']};bs={r['Stream_Id'] for r in rows if 'ds41_prefill_fused64::kernel(' in r['Kernel_Name']};assert len(fs)==len(bs)==1 and fs!=bs
F=sorted([r for r in rows if r['Stream_Id'] in fs],key=lambda r:int(r['Start_Timestamp']));B=sorted([r for r in rows if r['Stream_Id'] in bs],key=lambda r:int(r['Start_Timestamp']));assert len(rows)==1821 and len(F)==15*101 and len(B)==42*7
FG=[F[i*101:(i+1)*101] for i in range(15)];BG=[B[i*7:(i+1)*7] for i in range(42)]
def signature(g):return [(r['Kernel_Name'],r['Grid_Size_X'],r['Grid_Size_Y'],r['Workgroup_Size_X'],r['Workgroup_Size_Y']) for r in g]
assert all(signature(g)==signature(FG[0]) for g in FG);assert all(signature(g)==signature(BG[0]) for g in BG)
assert all(all('ds41_capture_prefill_slice' in r['Kernel_Name'] for r in g[-4:]) for g in FG)
assert all('ds41_prefill_fused64::kernel(' in g[5]['Kernel_Name'] and 'ds41_prefill_fused64::inverse_rope' in g[6]['Kernel_Name'] for g in BG)
for g in FG+BG:
 assert length(union(g))==sum(int(r['End_Timestamp'])-int(r['Start_Timestamp']) for r in g),'same-stream overlap unexpectedly present'
windows=re.findall(r'WINDOW members=(\d) concurrent=(\d) packets=(\d)',log);assert [(int(n),int(c),int(k)) for n,c,k in windows]==[(n,c,1) for n in [1,4] for c in [0,1,1,0]]
router=[8,16,26,36];shared=[73,77,82]
for i in router+shared:assert FG[0][i]['Kernel_Name'].startswith('Cijk_')
stages={'prepare_router_other':[i for i in range(71) if i not in router],'router_GEMM':router,'shared_GEMM':shared,'shared_conversion_GLU':[i for i in range(71,84) if i not in shared],'bulk_input_roster':list(range(84,87)),'compact_GU':[87,88],'native_GU':[89,90],'native_hidden':[91],'compact_down':[92,93],'native_down':[94,95],'combine':[96],'capture':list(range(97,101))}
assert sorted(sum(stages.values(),[]))==list(range(101))
for i,needle in [(87,'mmb_routed_glu'),(89,'native_gate_up'),(92,'mmb_routed_kernel'),(94,'native_project')]:assert needle in FG[0][i]['Kernel_Name']
# 1-based invocation identities, derived from the source's validated loop order.
packets=[(1,False,6,15,15),(1,True,7,16,16),(1,True,8,17,17),(1,False,9,18,18),(4,False,12,27,30),(4,True,13,31,34),(4,True,14,35,38),(4,False,15,39,42)]
result=[]
for members,concurrent,fi,bfirst,blast in packets:
 f=FG[fi-1];b=sum(BG[bfirst-1:blast],[]);fu=union(f);bu=union(b);cross=intersection(fu,bu);gpu_union=union(f+b);total_span=span(f+b)
 assert length(gpu_union)==length(fu)+length(bu)-length(cross)
 if not concurrent:assert not cross
 else:assert cross
 stage={name:ms(length(union([f[i] for i in idx]))) for name,idx in stages.items()};assert abs(sum(stage.values())-ms(length(fu)))<1e-8
 stage_overlap={name:ms(length(intersection(union([f[i] for i in idx]),bu))) for name,idx in stages.items()}
 bstage={name:ms(length(union([g[i] for g in BG[bfirst-1:blast] for i in idx]))) for name,idx in {'metadata_bounds':[0,1,2,3],'Qpack':[4],'fused64_consumer':[5],'inverse_RoPE':[6]}.items()}
 result.append(dict(members=members,concurrent=concurrent,FFN_invocation=fi,attention_invocations=[bfirst,blast],FFN_span_ms=ms(span(f)),attention_span_ms=ms(span(b)),FFN_kernel_union_ms=ms(length(fu)),attention_kernel_union_ms=ms(length(bu)),cross_kernel_intersection_ms=ms(length(cross)),combined_kernel_union_ms=ms(length(gpu_union)),packet_kernel_span_ms=ms(total_span),span_uncovered_by_these_kernels_ms=ms(total_span-length(gpu_union)),FFN_stage_ms=stage,FFN_stage_intersection_attention_ms=stage_overlap,attention_stage_ms=bstage))
summary={}
for n in [1,4]:
 arms={str(c):[r for r in result if r['members']==n and r['concurrent']==bool(c)] for c in [0,1]};entry={}
 for key in ['FFN_span_ms','attention_span_ms','FFN_kernel_union_ms','attention_kernel_union_ms','cross_kernel_intersection_ms','combined_kernel_union_ms','packet_kernel_span_ms','span_uncovered_by_these_kernels_ms']:
  entry[key]={arm:statistics.mean(r[key] for r in group) for arm,group in arms.items()}
 for key in ['FFN_stage_ms','FFN_stage_intersection_attention_ms','attention_stage_ms']:
  entry[key]={name:{arm:statistics.mean(r[key][name] for r in group) for arm,group in arms.items()} for name in result[0][key]}
 summary[str(n)]=entry
queues={}
for r in F+B:queues.setdefault(r['Stream_Id'],{});queues[r['Stream_Id']][r['Queue_Id']]=queues[r['Stream_Id']].get(r['Queue_Id'],0)+1
payload=dict(scope='Instrumented exact-binary kernel interval analysis; not benchmark, physical co-residency, idle or DDR attribution',integrity=dict(kernel_count=len(rows),FFN_passes=15,FFN_kernels_each=101,attention_calls=42,attention_kernels_each=7,full_name_grid_workgroup_signatures_identical=True,all_serial_cross_intersections_zero=True,all_concurrent_intersections_positive=True,interval_conservation_exact=True),stream_queue_counts=queues,FFN_stage_positions=stages,packets=result,summary=summary,source_trace_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.trace.glob('*.csv'))})
a.output.write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps({n:{k:v for k,v in s.items() if not isinstance(next(iter(v.values())),dict)} for n,s in summary.items()},indent=2))
