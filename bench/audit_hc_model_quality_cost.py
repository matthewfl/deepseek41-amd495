#!/usr/bin/env python3
"""Read-only HC cost attribution; HIP API correlation to enclosing node markers."""
import argparse,csv,json,pathlib,hashlib,collections
ap=argparse.ArgumentParser();ap.add_argument('run',type=pathlib.Path);ap.add_argument('--output',type=pathlib.Path,required=True);args=ap.parse_args()
result={'scope':'Profiled normal monolithic Generate, frozen initial roster; no serving/TPS/128K extrapolation','arms':{}}
for arm in ['OFF','ON']:
 d=args.run/arm/'sdk'; files=[d/('quality_'+n+'_trace.csv')for n in ['kernel','hip_api','marker_api']]
 kernels,apis,marks=[list(csv.DictReader(open(f)))for f in files];api_by_id={x['Correlation_Id']:x for x in apis};packets=[]
 for pre in [m for m in marks if m['Function'].startswith('ds4.prefill ')]:
  a,b=int(pre['Start_Timestamp']),int(pre['End_Timestamp'])
  nodes=[m for m in marks if a<=int(m['Start_Timestamp'])<=int(m['End_Timestamp'])<=b and m['Function'].startswith('ggml.dispatch ') and (('op=RMS_NORM 'in m['Function']and'out=f32[20480,2048,'in m['Function'])or('op=MUL_MAT 'in m['Function']and'out=f32[24,2048,'in m['Function']))]
  hits=[]
  for k in kernels:
   api=api_by_id.get(k['Correlation_Id'])
   if api is None:continue
   s,e=int(api['Start_Timestamp']),int(api['End_Timestamp']);owners=[m for m in nodes if int(m['Start_Timestamp'])<=s<=e<=int(m['End_Timestamp'])]
   if not owners:continue
   assert len(owners)==1
   assert a<=int(k['Start_Timestamp'])<=int(k['End_Timestamp'])<=b
   hits.append({'dispatch':k['Dispatch_Id'],'correlation':k['Correlation_Id'],'kernel':k['Kernel_Name'],'node':owners[0]['Function'],'API':api['Function'],'API_start':s,'API_end':e,'kernel_start':int(k['Start_Timestamp']),'kernel_end':int(k['End_Timestamp']),'duration_ms':(int(k['End_Timestamp'])-int(k['Start_Timestamp']))/1e6})
  family=collections.defaultdict(lambda:{'count':0,'ms':0.0})
  for h in hits:
   f=family[h['kernel']];f['count']+=1;f['ms']+=h['duration_ms']
  packets.append({'marker':pre['Function'],'start':a,'end':b,'wall_ms':(b-a)/1e6,'eligible_node_count':len(nodes),'selected_kernel_count':len(hits),'selected_kernel_ms':sum(h['duration_ms']for h in hits),'families':dict(family),'correlation_audit':hits})
 result['arms'][arm]={'input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in files},'packets':packets}
a=result['arms']['OFF']['packets'][1];b=result['arms']['ON']['packets'][1]
assert 'tokens=4097 'in a['marker']and' tokens=4097 'in b['marker'];assert a['selected_kernel_count']==b['selected_kernel_count']==84
result['diagnostic_bound']={'eligible_stage_saved_ms':a['selected_kernel_ms']-b['selected_kernel_ms'],'saved_over_OFF_prefill_percent':100*(a['selected_kernel_ms']-b['selected_kernel_ms'])/a['wall_ms'],'eliminate_entire_OFF_eligible_stage_percent':100*a['selected_kernel_ms']/a['wall_ms'],'not_a_speed_claim':True,'not_rescaled_to_128K':True}
args.output.write_text(json.dumps(result,indent=2)+'\n')
