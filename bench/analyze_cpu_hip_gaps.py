#!/usr/bin/env python3
"""Finalized traces only: disjoint GPU-gap/HIP API intersections, not causality."""
import argparse,bisect,collections,csv,heapq,json,pathlib

def union_size(intervals):
 end=None;total=0
 for s,e in sorted(intervals):
  if end is None or s>end:total+=e-s;end=e
  elif e>end:total+=e-end;end=e
 return total

def api_class(name):
 if any(x in name for x in ['StreamSynchronize','EventSynchronize','DeviceSynchronize']):return 'explicit_synchronize'
 if 'GraphInstantiate'in name or'GraphExec'in name:return 'graph_setup'
 if 'GraphLaunch'in name:return 'graph_launch'
 if any(x in name for x in ['Malloc','Free','MemPool','MemCreate','MemMap','MemUnmap']):return 'allocation_mapping'
 if 'Launch'in name:return 'kernel_launch'
 if 'Memcpy'in name or'Memset'in name:return 'copy_fill_API'
 if 'Event'in name or'StreamWait'in name:return 'event_stream_dependency'
 return 'other_HIP_API'

def split_gaps(gaps,apis):
 events=[]
 for i,(s,e,_)in enumerate(apis):events.extend([(s,1,i),(e,0,i)])
 for i,(s,e,*_)in enumerate(gaps):events.extend([(s,3,i),(e,2,i)])
 events.sort();active=set();heap=[];gap=None;cursor=events[0][0]if events else 0;totals=collections.Counter();target=collections.Counter();functions=collections.Counter();targetfunctions=collections.Counter();parts=[]
 for t,kind,i in events:
  while heap and heap[0][2]not in active:heapq.heappop(heap)
  if cursor<t and gap is not None:
   name=apis[heap[0][2]][2]if heap else'NO_OWNER_HIP_API';cl=api_class(name)if heap else'no_owner_API';d=t-cursor;totals[cl]+=d;functions[name]+=d;parts.append((cursor,t,name,gap))
   if gaps[gap][4]:target[cl]+=d;targetfunctions[name]+=d
  if kind==0:active.discard(i)
  elif kind==1:active.add(i);heapq.heappush(heap,(-apis[i][0],apis[i][1],i))
  elif kind==2:gap=None
  else:gap=i
  cursor=t
 assert sum(totals.values())==sum(e-s for s,e,*_ in gaps)
 return totals,target,functions,targetfunctions,parts

def selftest():
 gaps=[(10,30,'prev','next',True),(40,50,'prev','next',False)];apis=[(0,20,'hipStreamSynchronize'),(15,25,'hipLaunchKernel'),(45,55,'hipMalloc')];all_,target,_,_,_=split_gaps(gaps,apis)
 assert dict(all_)=={'explicit_synchronize':5,'kernel_launch':10,'no_owner_API':10,'allocation_mapping':5}
 assert sum(target.values())==20 and union_size([(0,20),(15,25),(45,55)])==35
 print('SELFTEST overlap/nested API, GPUgap partition, noAPI closure PASS')

def run(a):
 root=a.artifact
 for n in ['launcher-result.json','control-result.json']:
  assert json.loads((root/n).read_text())['returncode']==0,'refuse growing/nonterminal trace'
 gates=json.loads((root/'cpu-gate-events.json').read_text());assert [g['action']for g in gates]==['resume_after_ready','pause_after_requests']
 c=[json.loads((root/n).read_text())for n in ['query-clock-before.json','query-clock-after.json']];offset=sum(x['offset_ns']for x in c)//2
 streams=[json.loads(f.read_text())for f in(root/'control16k').glob('stream-*.json')];assert len(streams)==4
 start=max(int(min(s['request_started_monotonic']for s in streams)*1e9),gates[0]['after']['monotonic_ns'])+offset;end=min(int(max(s['request_started_monotonic']+s['time_to_first_token_s']for s in streams)*1e9),gates[1]['before']['monotonic_ns'])+offset
 owners=set()
 for r in csv.DictReader(next((root/'sdk').glob('*marker_api_trace.csv')).open()):
  if r['Function'].startswith('ds4.cohort.')and int(r['End_Timestamp'])>start and int(r['Start_Timestamp'])<end:owners.add(r['Thread_Id'])
 assert len(owners)==1,owners;owner=next(iter(owners));kernels=[]
 for r in csv.DictReader(next((root/'sdk').glob('*kernel_trace.csv')).open()):
  s,e=max(start,int(r['Start_Timestamp'])),min(end,int(r['End_Timestamp']))
  if s<e:kernels.append((s,e,r['Kernel_Name'],r['Correlation_Id']))
 kernels.sort();gaps=[];cursor=start;prev='HTTP_begin'
 for s,e,name,corr in kernels:
  if s>cursor:gaps.append((cursor,s,prev,name,'convert_bf16_to_f32_vec'in prev and'dequantize_mxfp8'in name,corr))
  if e>cursor:cursor=e;prev=name
 if cursor<end:gaps.append((cursor,end,prev,'HTTP_end',False,''))
 apis=[];bycorr=collections.defaultdict(list);other=[]
 for r in csv.DictReader(next((root/'sdk').glob('*hip_api_trace.csv')).open()):
  s,e=max(start,int(r['Start_Timestamp'])),min(end,int(r['End_Timestamp']))
  if s>=e:continue
  if r['Thread_Id']==owner:apis.append((s,e,r['Function']));bycorr[r['Correlation_Id']].append((s,e,r['Function']))
  else:other.append((s,e))
 totals,target,functions,targetfunctions,parts=split_gaps(gaps,apis);covered=sum(v for k,v in totals.items()if k!='no_owner_API');A=union_size([(x[0],x[1])for x in apis]);submission=collections.Counter();target_records=[];parts_by_gap=collections.defaultdict(list)
 for l,r,n,i in parts:parts_by_gap[i].append({'s':l,'e':r,'API':n})
 for idx,(s,e,prev,nxt,is_target,corr)in enumerate(gaps):
  if not is_target:continue
  calls=bycorr.get(corr,[]);cl='unmatched_correlation'
  if calls:
   cs,ce,cn=max(calls,key=lambda x:x[1]);cl='already_submitted_before_gap'if ce<=s else'API_started_during_gap'if cs>=s else'API_spans_gap_start'
  submission[cl]+=e-s
  target_records.append({'s':s,'e':e,'duration_ns':e-s,'following_kernel_correlation':corr,'matching_owner_APIs':calls,'submission_timing':cl,'pieces':parts_by_gap[idx]})
 result={'scope':'FinalizedHTTP+CPUgatewindow; unions not APIdupsum. TemporalAPI intersections/launchcorrelations are NOTCPUcriticalpath orhardwareidle.','start_ns':start,'end_ns':end,'owner_OS_TID':owner,'GPU_gap_ns':sum(x[1]-x[0]for x in gaps),'all_gap_exclusive_API_class_ns':dict(totals),'target_conversion_to_dequant_exclusive_API_class_ns':dict(target),'all_gap_innermost_API_function_ns':dict(functions.most_common()),'target_innermost_API_function_ns':dict(targetfunctions.most_common()),'owner_API_union_ns':A,'owner_API_union_in_GPU_gaps_ns':covered,'owner_API_union_during_recorded_GPU_ns':A-covered,'target_submission_class_ns':dict(submission),'longest_target_gaps':sorted(target_records,key=lambda x:x['duration_ns'],reverse=True)[:25],'limitations':['LongAPI spansGPUwork; onlygapintersectionchargedabove, notfullAPIduration.','NoAPIgap isnotautomaticallyCPUcompute: BLAS/HSAuninstrumentedwork,queue/devicewaitandprofilerworkremain.','gprofngTHRID/LWPIDlogicalIDs mustnotbeassumedOSTID. Identifyexecutionownerrolebyactualstager/SeqEnginecalltreeorprovemapping.','CPUexclusive/inclusivepercentages areonCPUtime, notwallfractions; multiprocess/workerCPUcanoverlap.','Sampling10msdoesnotresolveindividual2msGPUgaps. AlignCPUexperiment/gateclocksbeforetimefiltering; otherwiseaggregatepostreadyonly.']}
 # Owner API calls on one host thread cannot overlap each other except nested
 # instrumentation; union handles nesting without summing API durations.
 copy_union=union_size([(s,e)for s,e,n in apis if n=='hipMemcpy2DAsync'])
 copy_gap=functions.get('hipMemcpy2DAsync',0)
 result.update({'hipMemcpy2DAsync_owner_union_ns':copy_union,
  'hipMemcpy2DAsync_union_in_kernel_gaps_ns':copy_gap,
  'hipMemcpy2DAsync_union_during_recorded_kernels_ns':copy_union-copy_gap,
  'hipMemcpy2DAsync_union_note':'Single owner calls; gap intersection uses innermost API partition. Kernel absence excludes untraced SDMA; this run did not enable memory-copy-trace.'})
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path,nargs='?');p.add_argument('--output',type=pathlib.Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
 if a.selftest:selftest()
 else:run(a)
