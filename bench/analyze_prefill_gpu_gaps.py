#!/usr/bin/env python3
"""Offline gaps in GPU interval presence; never infer CPU stacks or hardwareidle."""
import argparse,bisect,collections,csv,heapq,json,pathlib,hashlib
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();root=a.artifact
band=json.loads((root/'band-analysis.json').read_text());start,end=band['begin_ns'],band['end_ns'];owner=next(iter(band['cohort_marker_hostthreads']));offset=band['clock_offset_ns']
kernels=[]
for r in csv.DictReader(next((root/'sdk').glob('*kernel_trace.csv')).open()):
 s,e=max(start,int(r['Start_Timestamp'])),min(end,int(r['End_Timestamp']))
 if s<e:kernels.append((s,e,r['Kernel_Name']))
kernels.sort();gaps=[];cursor=start;previous='HTTP_begin'
for s,e,name in kernels:
 if s>cursor:gaps.append((cursor,s,previous,name))
 if e>cursor:cursor=e;previous=name
if cursor<end:gaps.append((cursor,end,previous,'HTTP_end'))
gap_starts=[x[0]for x in gaps];gap_ends=[x[1]for x in gaps];total=sum(x[1]-x[0]for x in gaps)
# Intersection durations of each independently observed marker. Parent/child
# scopes intentionally overlap; these totals must NOT be added across names.
markers=[];byname=collections.Counter();count=collections.Counter();examples=collections.defaultdict(list)
for r in csv.DictReader(next((root/'sdk').glob('*marker_api_trace.csv')).open()):
 if r['Thread_Id']!=owner:continue
 s,e=max(start,int(r['Start_Timestamp'])),min(end,int(r['End_Timestamp']))
 if s>=e:continue
 name=r['Function'].split()[0]
 if not name.startswith('ds4.'):continue
 i=bisect.bisect_right(gap_ends,s);overlap=0
 while i<len(gaps)and gaps[i][0]<e:
  overlap+=max(0,min(e,gaps[i][1])-max(s,gaps[i][0]));i+=1
 if overlap:byname[name]+=overlap;count[name]+=1;markers.append((s,e,name))
# Disjoint attribution only inside GPU-gap intervals, latest-start inner scope
# on the verified ownerthread. Track ambiguity if nonnested scopes overlap.
events=[]
for i,(s,e,n)in enumerate(markers):events.extend([(s,1,i),(e,0,i)])
for i,(s,e,*_)in enumerate(gaps):events.extend([(s,3,i),(e,2,i)])
events.sort();active=set();heap=[];gap=None;cursor=start;exclusive=collections.Counter();pieces=[]
for t,kind,i in events:
 while heap and heap[0][2]not in active:heapq.heappop(heap)
 if cursor<t and gap is not None:
  name=markers[heap[0][2]][2]if heap else'unmarked_ownerthread';exclusive[name]+=t-cursor;pieces.append((cursor,t,name,gap))
 if kind==0:active.discard(i)
 elif kind==1:active.add(i);heapq.heappush(heap,(-markers[i][0],markers[i][1],i))
 elif kind==2:gap=None
 else:gap=i
 cursor=t
assert sum(exclusive.values())==total==band['outside_gpu_union_ns']
# Neighbor pairs aggregate WHOLE gaps, independent of finer marker splitting.
pairs=collections.Counter();pair_count=collections.Counter();pair_durations=collections.defaultdict(list);hist=collections.Counter();hist_count=collections.Counter()
for s,e,prev,nxt in gaps:
 d=e-s;pairs[(prev,nxt)]+=d;pair_count[(prev,nxt)]+=1;pair_durations[(prev,nxt)].append(d);bucket='under10us'if d<10000 else'10-100us'if d<100000 else'0.1-1ms'if d<1000000 else'1-10ms'if d<10000000 else'10-100ms'if d<100000000 else'100ms_plus';hist[bucket]+=d;hist_count[bucket]+=1
samples=[json.loads(l)for l in (root/'process-gpu-samples.jsonl').open()];sample_rows=[]
for prev,cur in zip(samples,samples[1:]):
 s,e=prev['monotonic_ns']+offset,cur['monotonic_ns']+offset
 if e<=start or s>=end:continue
 i=bisect.bisect_right(gap_ends,s);overlap=0
 while i<len(gaps)and gaps[i][0]<e:overlap+=max(0,min(e,gaps[i][1])-max(s,gaps[i][0]));i+=1
 before={str(t['tid']):t for t in prev['threads']};threads=[]
 for t in cur['threads']:
  old=before.get(str(t['tid']))
  if old:threads.append({'tid':t['tid'],'runtime_delta_ns':int(t['runtime_ns'])-int(old['runtime_ns']),'runqueue_delta_ns':int(t['runqueue_wait_ns'])-int(old['runqueue_wait_ns']),'wchan_at_interval_end':t['wchan']})
 sample_rows.append({'s':s,'e':e,'GPU_gap_ns':overlap,'gap_fraction':overlap/(e-s),'top_runtime_threads':sorted(threads,key=lambda x:x['runtime_delta_ns'],reverse=True)[:6]})
result={'scope':'GPUintervalabsence, NOThardwareidle orCPUcriticalpath. Owner-thread innermost temporalmarker attribution, NOTkernel-launch correlation.','artifact':str(root),'owner_tid':owner,'clock_offset_once_ns':offset,'gap_count':len(gaps),'gap_total_ns':total,'closure_minus_existing_ns':total-band['outside_gpu_union_ns'],'gap_histogram_duration_ns':dict(hist),'gap_histogram_count':dict(hist_count),'exclusive_gap_by_innermost_marker_ns':dict(exclusive.most_common()),'overlapping_marker_gap_intersection_ns':dict(byname.most_common()),'marker_intersections_NOT_ADDITIVE':True,'top_neighbor_pairs':[{'preceding':k[0],'following':k[1],'gap_ns':v,'count':pair_count[k],'mean_gap_ns':v/pair_count[k],'median_gap_ns':sorted(pair_durations[k])[len(pair_durations[k])//2]}for k,v in pairs.most_common(25)],'top_gaps':[{'s':s,'e':e,'duration_ns':e-s,'preceding':pr,'following':nx,'marker_pieces':[{'s':ps,'e':pe,'name':n}for ps,pe,n,i in pieces if i==idx]}for idx,(s,e,pr,nx)in sorted(enumerate(gaps),key=lambda z:z[1][1]-z[1][0],reverse=True)[:25]],'coarse_samples_high_gap':sorted(sample_rows,key=lambda z:z['gap_fraction'],reverse=True)[:15],'limitations':['KernelCSV excludesCPUactivity/queuewait/copiesnotrepresentedaskernels; GPUabsence isnotdeviceidleproof.','Innermostmarker identifiescode scopesonly; CPUwork vs blocking/synchronization requiresstackprofile.','Per-nameintersectiontotals are nested/overlapping and NOTadditive; exclusivegapcategoriescloseexactly.','Processsamplescoarse intervalcorrelations, wchanonlyendpoint, no offCPUstackcausality.','Both existingperfcyclesandcpu-clockrequestsfailed255; noCPUstackprofileexists.']}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
