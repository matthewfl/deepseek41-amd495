import pathlib,json,collections,hashlib
root=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1/route-histograms');sum=collections.defaultdict(collections.Counter);hashes={}
for p in root.glob('*.json'):
 d=json.loads(p.read_text());hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 for n,f in zip(d['expert_counts'],d['formats']):
  if not n:continue
  role='native' if f==4 else 'compact';s=sum[role];s['routes']+=n;s['active_expert_observations']+=1;s['issued16_rows']+=(n+15)//16*16
  bn=128 if n>=65 else 64;t=(n+bn-1)//bn;s['descriptor_tiles']+=t;s['BN_reserved_rows']+=t*bn;s['big_tiles' if n>=65 else 'small_tiles']+=t
  doubled=2*n;bn2=128 if doubled>=65 else 64;s['two_identical_calls_tiles']+=2*t;s['hypothetical_merged2n_tiles']+=(doubled+bn2-1)//bn2
result={'scope':'85selectedroutehistograms,notwholeprofilecensus;TAIL predicates reduceNwork to16rowfragments;M/Kdimensionsalltiledivisible','input_hashes':hashes,'formats':{}}
for role,s in sum.items():
 r=dict(s);r['WMMA_issued_over_useful']=s['issued16_rows']/s['routes'];r['avoidable_issued_fraction']=1-s['routes']/s['issued16_rows'];r['BN_reserved_over_useful_NOT_WMMA']=s['BN_reserved_rows']/s['routes'];r['identical2call_proxy_decode_tile_reduction']=1-s['hypothetical_merged2n_tiles']/s['two_identical_calls_tiles'];r['GU_useful_FLOPs']=s['routes']*4*5120*2304;r['GU_issued_FLOPs']=s['issued16_rows']*4*5120*2304;r['down_useful_FLOPs']=s['routes']*2*5120*2304;r['down_issued_FLOPs']=s['issued16_rows']*2*5120*2304;result['formats'][role]=r
out=pathlib.Path('/home/llm-server/ds41-route-hist/docs/evidence/route-issued-work-gate/receipt.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['formats'],indent=2))
