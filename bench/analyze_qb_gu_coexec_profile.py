#!/usr/bin/env python3
"""Read actual named-packet kernel/API intervals; no occupancy/DDR inference."""
import argparse,csv,json
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path);a=ap.parse_args();sdk=a.run/'sdk'
read=lambda n:list(csv.DictReader((sdk/('qb-gu_'+n+'_trace.csv')).open()))
kernels=read('kernel');markers=read('marker_api');apis=read('hip_api')
def start(k):return int(k['Start_Timestamp'])
def end(k):return int(k['End_Timestamp'])
def ms(k):return(end(k)-start(k))/1e6
def union(intervals):
 total=0;right=None
 for x,y in sorted(intervals):
  if right is None or x>right:total+=y-x;right=y
  elif y>right:total+=y-right;right=y
 return total/1e6
frozen=list(csv.DictReader((Path(__file__).resolve().parents[1]/'docs/evidence/dense-qb-rocblas-att/qb-first_kernel_trace.csv').open()))[0]
result={'scope':'one instrumented synthetic packet per mode; interval overlap, not WGP residency or DDR evidence','packets':{}}
for mark in markers:
 lo,hi=start(mark),end(mark);ks=[k for k in kernels if start(k)>=lo and end(k)<=hi];assert len(ks)==5
 qb=[k for k in ks if k['Kernel_Name'].startswith('Cijk_')];gu=[k for k in ks if 'selector_codebook_gu('in k['Kernel_Name']];assert len(qb)==1 and len(gu)==4
 qb=qb[0];assert qb['Kernel_Name']==frozen['Kernel_Name']
 for field in ['LDS_Block_Size','Scratch_Size','VGPR_Count','SGPR_Count','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']:assert qb[field]==frozen[field]
 overlap=sum(max(0,min(end(qb),end(k))-max(start(qb),start(k)))for k in gu)/1e6
 records=[]
 for k in sorted(ks,key=start):
  api=next(x for x in apis if x['Correlation_Id']==k['Correlation_Id']);records.append(dict(k,start_relative_ms=(start(k)-lo)/1e6,end_relative_ms=(end(k)-lo)/1e6,duration_ms=ms(k),submit_start_relative_ms=(start(api)-lo)/1e6,submit_end_relative_ms=(end(api)-lo)/1e6))
 result['packets'][mark['Function']]={'marker_ms':ms(mark),'kernel_sum_ms':sum(map(ms,ks)),'execution_union_ms':union([(start(k),end(k))for k in ks]),'first_to_last_ms':(max(map(end,ks))-min(map(start,ks)))/1e6,'QB_GU_intersection_ms':overlap,'QB_ms':ms(qb),'GU_sum_ms':sum(map(ms,gu)),'QB_symbol_and_resources_match_frozen':True,'kernels':records}
s,c=result['packets'].values();result['QB_duration_inflation']=c['QB_ms']/s['QB_ms'];result['GU_sum_duration_inflation']=c['GU_sum_ms']/s['GU_sum_ms'];result['GU_individual_duration_inflation']=[x['duration_ms']/y['duration_ms']for x,y in zip([k for k in c['kernels']if 'selector_codebook_gu('in k['Kernel_Name']],[k for k in s['kernels']if 'selector_codebook_gu('in k['Kernel_Name']])]
out=json.dumps(result,indent=2)+'\n';print(out,end='')
if a.output:a.output.write_text(out)
