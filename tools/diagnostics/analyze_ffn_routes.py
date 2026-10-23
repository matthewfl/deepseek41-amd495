import argparse,json,pathlib,collections,math
parser=argparse.ArgumentParser(description="Independently validate captured typed FFN routes and measure weight reuse bounds")
parser.add_argument("archive",type=pathlib.Path)
parser.add_argument("--output",type=pathlib.Path)
parser.add_argument("--experts",type=int,default=384)
args=parser.parse_args()
root=args.archive
records=[];windows=[];total=collections.Counter();perlayer=collections.defaultdict(list)
for d in sorted(root.iterdir()):
 m=json.loads((d/'metadata.json').read_text());layers=json.loads((d/'routes.json').read_text());h=json.loads((d/'histogram.json').read_text());assert m['success'] and len(layers)==40 and sorted(l['layer'] for l in layers)==list(range(40))
 agg=collections.Counter();hist=collections.Counter();chist=collections.Counter()
 for l in layers:
  assert l['q']==m['q'] and len(l['routes'])==m['q'] and l['positions']==m['positions']
  assert all(len(row)==l['routes_per_token'] for row in l['routes'])
  by={};counts=collections.Counter(); cc=collections.Counter();active=invalid=zero=dup=0
  for ti,row in enumerate(l['routes']):
   seen=set()
   for v in row:
    assert math.isfinite(v['weight']) and isinstance(v['id'],int)
    if v['id']<0 or v['id']>=args.experts:invalid+=1;continue
    if not v['weight']:zero+=1;continue
    active+=1;dup+=v['id'] in seen;seen.add(v['id']);by.setdefault(v['format'],collections.defaultdict(set))[v['id']].add(ti)
   for eid in seen:counts[eid]+=1
  for codec,groups in by.items():
   n=sum(map(len,groups.values()));u=len(groups);pairs=sum(len(ts)//2 for ts in groups.values());saving=n-u
   c=collections.Counter(slots=n,unique=u,saved=saving,pairs=pairs)
   for k,v in c.items():agg[f'{codec}_{k}']+=v;total[f'{codec}_{k}']+=v
   rec=dict(window=d.name,layer=l['layer'],codec=codec,slots=n,unique=u,saved=saving,pairs=pairs,frac=saving/n if n else 0,hist=dict(collections.Counter(map(len,groups.values()))))
   records.append(rec)
   if codec==16:perlayer[l['layer']].append(rec)
  cgroups=by.get(16,{})
  for ts in cgroups.values():cc[len(ts)]+=1
  s=l['summary'];expected=[sum(n==k for n in counts.values()) for k in range(m['q']+1)];ce=[cc[k] for k in range(m['q']+1)]
  assert s['active_slots']==active and s['invalid_id_slots']==invalid and s['zero_weight_slots']==zero and s['duplicate_slots_within_token']==dup
  assert s['experts_by_token_multiplicity']==expected and s['compact_experts_by_token_multiplicity']==ce
  assert s['unique_experts']==len(counts) and s['potential_weight_reads_saved']==active-len(counts)
  assert s['q2_payload_bytes_without_reuse']==sum(map(len,cgroups.values()))*s['q2_expert_payload_bytes']
  assert s['q2_payload_bytes_with_perfect_reuse']==len(cgroups)*s['q2_expert_payload_bytes']
  for k,n in enumerate(expected):hist[k]+=n
  for k,n in enumerate(ce):chist[k]+=n
 assert h['experts_by_token_multiplicity']==[hist[k] for k in range(m['q']+1)]
 assert h['compact_experts_by_token_multiplicity']==[chist[k] for k in range(m['q']+1)]
 windows.append(dict(window=d.name,positions=m['positions'],counts=dict(agg),compact_saved_fraction=agg['16_saved']/agg['16_slots'],compact_pair_fraction=agg['16_pairs']/agg['16_slots'],compact_hist=dict(chist)))
summary=dict(windows=windows,totals=dict(total),records=records,layer_compact=[dict(layer=i,slots=sum(r['slots'] for r in rs),saved=sum(r['saved'] for r in rs),pairs=sum(r['pairs'] for r in rs),saved_fraction=sum(r['saved'] for r in rs)/sum(r['slots'] for r in rs)) for i,rs in sorted(perlayer.items())])
path=args.output or root.parent.parent/'route-reuse-analysis.json';path.write_text(json.dumps(summary,indent=2)+'\n')
print('ALL RAW/HIST CHECKS PASSED; result',path)
print('TOTAL',dict(total))
for w in windows:print(w['window'],w['compact_saved_fraction'],w['compact_pair_fraction'],w['compact_hist'])
compact=[r for r in records if r['codec']==16]
for threshold in [1/6,1/4,1/3,0.4,0.5,0.6]:
 selected=[r for r in compact if r['frac']>=threshold]
 print('THRESH',threshold,'eligible',len(selected),'/',len(compact),'selected_slotshare',sum(r['slots'] for r in selected)/total['16_slots'],'savedfraction_global',sum(r['saved'] for r in selected)/total['16_slots'])
print('LAYERS',[(r['layer'],round(r['saved_fraction'],3)) for r in summary['layer_compact']])
