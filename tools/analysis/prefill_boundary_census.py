#!/usr/bin/env python3
"""Offline HTTP-clipped census; adjacency does not prove tensor/API identity."""
import argparse,collections,csv,hashlib,json,pathlib,statistics
p=argparse.ArgumentParser();p.add_argument('--run',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
analysis=a.run/'analysis.json';trace=next((a.run/'sdk').glob('*kernel_trace.csv'));x=json.loads(analysis.read_text());first,last=x['begin_ns'],x['end_ns'];rows=[];groups=collections.defaultdict(lambda:{'calls':0,'kernel_s':0,'token_rows':0})
for r in csv.DictReader(trace.open()):
 s,e=int(r['Start_Timestamp']),int(r['End_Timestamp'])
 if e<=first or s>=last:continue
 n=r['Kernel_Name'];kind='half' if 'cpy_scalar_contiguous<float, __half>' in n else 'copy512' if n=='__amd_rocclr_copyBuffer' and r['Grid_Size_X']=='512' else 'other'
 rows.append((s,e,kind))
 for marker in ('ds4_hc_post_vec4_kernel','ds4_hc_collapse_kernel','ds4_hc_pre_mix_kernel_t'):
  if marker in n:
   g=groups[marker];g['calls']+=1;g['kernel_s']+=(e-s)/1e9;g['token_rows']+=int(r['Grid_Size_Y'])
 if kind!='other':
  g=groups[kind];g['calls']+=1;g['kernel_s']+=(e-s)/1e9
rows.sort();previous=None;covered=first;adj=collections.defaultdict(lambda:[0,0,[]])
for s,e,kind in rows:
 gap=max(0,s-covered)
 if previous and (previous,kind) in [('half','copy512'),('copy512','half')]:
  v=adj[previous+'->'+kind];v[0]+=1;v[1]+=gap;v[2].append(gap)
 covered=max(covered,e);previous=kind
result={'scope':__doc__,'analysis':str(analysis),'analysis_sha256':hashlib.sha256(analysis.read_bytes()).hexdigest(),'trace':str(trace),'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest(),'begin_ns':first,'end_ns':last,'wall_s':x['wall_s'],'gpu_uncovered_wall_s':x['gpu_uncovered_wall_s'],'groups':dict(groups),'adjacency':{k:{'count':v[0],'actual_globally_uncovered_gap_s':v[1]/1e9,'median_gap_us':statistics.median(v[2])/1000} for k,v in adj.items()}}
a.output.write_text(json.dumps(result,indent=2)+'\n')
