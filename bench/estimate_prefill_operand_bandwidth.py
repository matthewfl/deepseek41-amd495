#!/usr/bin/env python3
"""CPU-only representative source-operand model; NOT physical DDR or a bound."""
import argparse,hashlib,json,math,pathlib
p=argparse.ArgumentParser();p.add_argument('--budget',type=pathlib.Path,required=True);p.add_argument('--seconds',type=float,default=1350.421);p.add_argument('--routed-gbps',type=float,default=29.5);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
s=json.loads((a.budget/'estimate.json').read_text());streams=s['streams'];tokens=streams*s['prompt_tokens'];duration=a.seconds
roles={};dense=once=0
for name,v in s['roles'].items():
 if 'exps' in name:continue
 r0=r1=0
 for b in v['bindings']:
  K,M=b['shape'][:2];N=b['rows'];c=b['multiplicity']
  # Representative plain BF16 A[M,K] B[K,N] C[M,N],128x128 output tiles.
  r0+=c*2*(K*M+K*N+M*N)
  r1+=c*2*(K*M*math.ceil(N/128)+K*N*math.ceil(M/128)+M*N)
 roles[name]={'once_per_binding_BF16_proxy_bytes':streams*r0,'representative_tiled_BF16_proxy_bytes':streams*r1}
 once+=streams*r0;dense+=streams*r1
pairs=streams*sum(l['attention_pairs']for l in s['layers']);rows=streams*sum(l['full_rows']for l in s['layers']);rectangle=streams*sum(l['index_rectangle_pairs']for l in s['layers'])
kv=pairs*2048 # QK1024B plus all8PVdimensiontiles collectively1024B.
prob=rows*640*64*(4+4+2+8*2)
qio=rows*(64*512*4+64*512*2+10*64*512*2+64*512*4)
index_low=rectangle*(256/32+32*128*2/128+4)
index_high=rectangle*(256/32+32*128*4/128+4)
metric=lambda b:{'bytes':int(b),'TB_decimal':b/1e12,'GBps_at_observed_wall':b/duration/1e9,'MB_per_prompt_token':b/tokens/1e6,'GBps_at1000_tokens_per_s':b/tokens*1000/1e9}
index_actual=rectangle*(256+128+4) # actualDIRECT_B=true,CACHE_B=false,F16_Q=false; excludesweights/masks/fragmentreplication
nonlow=dense+kv+prob+qio+index_actual;nonhigh=nonlow
result={'scope':'Representative logical global operand payload model, not measuredDDR, cachemisses, hardwareutilization, physicalbound or causalruntimefraction.','inputs':{'budget_directory':str(a.budget),'sha256':{n:hashlib.sha256((a.budget/n).read_bytes()).hexdigest()for n in ['estimate.json','descriptors.json','plan.csv']},'wall_seconds':duration,'prompt_tokens':tokens,'aggregate_tokens_per_s':tokens/duration,'external_routed_proxy_GBps':a.routed_gbps},'counts':{'four_stream_attention_pairs':pairs,'four_stream_full_rows':rows,'four_stream_index_rectangle_pairs':rectangle},'components':{'dense_once_per_binding_BF16_proxy':metric(once),'dense_representative128x128':metric(dense),'attention_KV':metric(kv),'attention_score_probability640capacity':metric(prob),'attention_Qpack_query_reload_output':metric(qio),'attention_total':metric(kv+prob+qio),'indexer_actual_direct_uncached_F32_query':metric(index_actual),'indexer_hypothetical_F16_query_cached_keys':metric(index_low),'indexer_hypothetical_F32_query_cached_keys':metric(index_high)},'dense_roles':roles,'nonrouted_range_GBps':[nonlow/duration/1e9,nonhigh/duration/1e9],'with_external_routed_range_GBps':[nonlow/duration/1e9+a.routed_gbps,nonhigh/duration/1e9+a.routed_gbps],'with_external_routed_range_GBps_at1000':[(nonlow/duration/1e9+a.routed_gbps)*1000/(tokens/duration),(nonhigh/duration/1e9+a.routed_gbps)*1000/(tokens/duration)],'assumptions':['Dense BF16128x128 tiling is representative, NOT all actual GEMMs: groupedoutputA, actualrocBLASgeometry, packedshared batching and nonBF16weightcodecs/conversions are not reproduced.','Once-per-binding dense proxy is arithmetic bookkeeping, NOT actualprecisiontraffic or physicalminimum.','Attention applies qualified two-pass source geometry to plan fullrows: QKsharesKV across64heads; PV8tiles partitionD512 but reloadallprobabilities. Fixed640scorecapacity includesmaskedscore/probslots.','Early/rawonly and short-tail fusedattention fallbacks differ; this is a qualified approximation, not exactexecutedkernelcount.','ACTUALindexerDIRECT_B=true,CACHE_B=false,F16_Q=false reloadsBF16keysperhead:256B/pairkeys+128Bquery+4Bscore. HypotheticalCACHE_B8B/pairkeymetricsretainedforcomparisonONLY. Fragmentreplication,padding,masks,weights,selection/topknotcounted; weightsadd1B/pair.','Cachecanreduce source requests reachingDDR. No interCTA-cache assumption for representative dense; actualattentionKVreuse acrossqueries mayreduceDDR.','Otherconversions/selection/normalization/copies/Engramlookup/controltraffic are omitted.','External routed29.5GBps is independently supplied estimate, not derived here; no claim that sum approaches hardwarebandwidthroof.']}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['components'],indent=2))
