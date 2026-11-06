#!/usr/bin/env python3
"""Correlate kernels through HIP launch IDs to PREP/node ROCTX scopes."""
import pathlib,csv,json,re,collections
p=pathlib.Path.home()/'.cache/ds41-runs/current-prep-packet-v4';t=p/'trace-v1';s=t/'sdk'
def rows(n):
 r=list(csv.DictReader(open(s/f'prep_{n}_trace.csv')))
 for x in r:x['begin']=int(x['Start_Timestamp']);x['end']=int(x['End_Timestamp'])
 return r
kernels=rows('kernel');apis=rows('hip_api');markers=rows('marker_api');byid={x['Correlation_Id']:x for x in apis}
packets=sorted([x for x in markers if x['Function'].startswith('ds4.layer_range ')],key=lambda x:x['begin']);assert len(packets)==4
out=[]
def union(items):
 total=0;end=0
 for a,b in sorted(items):total+=max(0,b-max(a,end));end=max(end,b)
 return total
for i,scope in enumerate(packets):
 layer=8 if i<2 else 9;census=not i%2;nodes=sorted([x for x in markers if x['Function'].startswith('ggml.dispatch ') and scope['begin']<=x['begin'] and x['end']<=scope['end']],key=lambda x:x['begin'])
 groups=[]
 for n in nodes:
  graph=re.search(r'graph=(\S+)',n['Function']).group(1)
  if not groups or groups[-1][0]!=graph:groups.append((graph,[]))
  groups[-1][1].append(n)
 assert [len(x[1])for x in groups]==([5,74,1,5]if layer==8 else[5,24,1,5])
 nodephase={id(n):phase for (_,ns),phase in zip(groups,['HC_pre_attention','attention','HC_post_attention','HC_pre_FFN'])for n in ns}
 phasefamily=collections.defaultdict(lambda:collections.Counter());names=collections.Counter();nodecost=collections.Counter();assigned=[];unmarked=[]
 for k in kernels:
  api=byid.get(k['Correlation_Id']);assert api is not None
  if not(scope['begin']<=api['begin'] and api['end']<=scope['end']):continue
  match=[n for n in nodes if n['begin']<=api['begin'] and api['end']<=n['end']];assert len(match)<=1
  phase=nodephase[id(match[0])]if match else'unmarked';duration=k['end']-k['begin'];name=k['Kernel_Name'];names[name]+=duration;phasefamily[phase][name]+=duration;assigned.append(k)
  if match:nodecost[match[0]['Function']]+=duration
  else:unmarked.append(k)
 inside=[a for a in apis if scope['begin']<=a['begin'] and a['end']<=scope['end']];apicost=collections.Counter();apicount=collections.Counter()
 for a in inside:apicost[a['Function']]+=a['end']-a['begin'];apicount[a['Function']]+=1
 intervals=sorted((k['begin'],k['end'])for k in assigned);gaps=[]
 for (_,end),(start,_)in zip(intervals,intervals[1:]):
  if start>end:gaps.append((start-end,end,start))
 out.append({'ordinal':i+1,'layer':layer,'census':census,'scope_ms':(scope['end']-scope['begin'])/1e6,'node_dispatch_counts':[len(x[1])for x in groups],'kernel_count':len(assigned),'kernel_sum_ms':sum(b-a for a,b in intervals)/1e6,'kernel_union_ms':union(intervals)/1e6,'kernel_envelope_ms':(intervals[-1][1]-intervals[0][0])/1e6,'unmarked_kernels':len(unmarked),'phases_kernel_sum_ms':{phase:sum(c.values())/1e6 for phase,c in phasefamily.items()},'kernel_names_ms':dict((k,v/1e6)for k,v in names.most_common()),'top_nodes_kernel_ms':[(n,v/1e6)for n,v in nodecost.most_common(15)],'api_sum_ms':dict((k,v/1e6)for k,v in apicost.most_common()),'api_counts':dict(apicount),'largest_kernel_gaps_ms':[(a/1e6,b,c)for a,b,c in sorted(gaps,reverse=True)[:10]],'scope':[scope['begin'],scope['end']]})
result={'scope':'Synthetic PREP packet; 4 exact ROCTX layer scopes. Kernel-to-node attribution by HIP API correlation and CPU launch enclosure, not GPU-duration enclosure. API durations can overlap GPU work and cannot be added to kernel sums. Gaps are gaps in observed kernel dispatch, not global GPU idle. Census print affects reference wall.','packets':out,'all_kernel_count':len(kernels),'all_api_count':len(apis),'all_marker_count':len(markers)}
(t/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
for x in out:
 print('PACKET',x['ordinal'],'layer',x['layer'],'census',x['census'],'scope_ms',x['scope_ms'],'kernel_sum_ms',x['kernel_sum_ms'],'union_ms',x['kernel_union_ms'],'kernels',x['kernel_count'],'phases',x['phases_kernel_sum_ms'])
 for k,v in list(x['kernel_names_ms'].items())[:8]:print(round(v,4),k[:160])
 print('APIs',list(x['api_sum_ms'].items())[:5])
