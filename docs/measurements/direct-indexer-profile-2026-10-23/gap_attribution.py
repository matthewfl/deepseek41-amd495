import csv,json,bisect,collections,pathlib
p=pathlib.Path('/home/llm-server/.cache/ds41-runs/decode17-normal-direct-q3-profile');x=json.load(open(p/'analysis.json'));w=next(w for w in x['phase_windows']if w['name']=='cold64k_decode_rounds_envelope');lo,hi=w['cpu_begin_ns'],w['cpu_end_ns'];n=w['round_count'];ks=[]
for r in csv.DictReader(open(p/'profile/server_kernel_trace.csv')):
 a,b=max(lo,int(r['Start_Timestamp'])),min(hi,int(r['End_Timestamp']))
 if a<b:ks.append((a,b))
ks.sort();u=[]
for a,b in ks:
 if u and a<=u[-1][1]:u[-1]=(u[-1][0],max(b,u[-1][1]))
 else:u.append((a,b))
gaps=[];cur=lo
for a,b in u:
 if a>cur:gaps.append((cur,a))
 cur=b
if cur<hi:gaps.append((cur,hi))
ends=[b for a,b in gaps]
def overlap(a,b):
 i=bisect.bisect_right(ends,a);s=0
 while i<len(gaps) and gaps[i][0]<b:
  s+=max(0,min(b,gaps[i][1])-max(a,gaps[i][0]));i+=1
 return s
out={}
for suffix,key in [('hip_api','Function'),('marker_api','Function')]:
 stats=collections.defaultdict(lambda:[0,0])
 for r in csv.DictReader(open(p/f'profile/server_{suffix}_trace.csv')):
  a,b=max(lo,int(r['Start_Timestamp'])),min(hi,int(r['End_Timestamp']))
  if a>=b:continue
  name=r.get(key,''); name=name.split(' ')[0]
  if suffix=='marker_api' and not(name.startswith('ds4.')or name.startswith('ggml.dispatch')):continue
  s=overlap(a,b)
  if s:stats[name][0]+=s;stats[name][1]+=1
 out[suffix]=[{'name':k,'uncovered_ms_per_round':v[0]/n/1e6,'count_per_round':v[1]/n}for k,v in sorted(stats.items(),key=lambda z:-z[1][0])]
out['gap_ms_per_round']=sum(b-a for a,b in gaps)/n/1e6;out['largest_gaps_ms']=[(b-a)/1e6 for a,b in sorted(gaps,key=lambda t:t[1]-t[0],reverse=True)[:20]];out['note']='API and marker intersections are overlapping attribution, never additive or removable-time claims.'
(p/'uncovered-gap-attribution.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2)[:6000])
