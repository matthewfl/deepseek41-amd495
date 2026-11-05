#!/usr/bin/env python3
"""Logical dot FLOPs from actual tensor metadata and compiled scheduling headers.
No tensor payloads, backend, inference, or throughput measurement.
"""
import argparse,csv,json,math,pathlib,collections,sys
p=argparse.ArgumentParser();p.add_argument('--descriptors',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True)
p.add_argument('--prompt-tokens',type=int,default=131072);p.add_argument('--chunk-rows',type=int,default=2048);a=p.parse_args()
if a.prompt_tokens<7 or not 6<=a.chunk_rows<=8192:p.error('invalid prompt/chunk geometry')
PROMPT=a.prompt_tokens;N=PROMPT-1;STREAMS=4
descriptor=json.load(open(a.descriptors));weights=descriptor['tensors'];byname={t['name']:t for t in weights}
D=byname['blk.0.attn_kv.weight']['shape'][1]
H=byname['blk.0.attn_q_b.weight']['shape'][1]//D
ID=byname['blk.2.indexer.attn_k.weight']['shape'][1]
IH=byname['blk.2.indexer.attn_q_b.weight']['shape'][1]//ID
assert (D,H,ID,IH)==(512,64,128,32)
intervals=[list(map(int,r)) for r in csv.reader(open(a.plan))]
assert intervals and all(len(r)==7 for r in intervals)
assert all(0<=layer<40 and 0<=pos<N and 0<band<=a.chunk_rows and
           pos+band<=N and pos<=first and 0<count<=band and
           first+count<=pos+band and kv in (0,1)
           for layer,pos,band,first,count,kv,floor in intervals)
initial=[r for r in intervals if r[0]==0]
assert initial[0][1]==0 and initial[-1][1]+initial[-1][2]==N
assert sum(r[4] for r in initial)==N
assert all(x[1]+x[2]==y[1] for x,y in zip(initial,initial[1:]))
ratios=descriptor['metadata']['deepseek41.compress_ratios']
sources=set(descriptor['metadata']['deepseek41.kv_source_layer_ids']);index_sources=set(descriptor['metadata']['deepseek41.index_source_layer_ids'])
assert len(ratios)==40 and max(sources)==20 and descriptor['metadata']['deepseek41.num_experts_per_tok']==6
rows=[{'layer':i,'full_rows':0,'kv_only_rows':0,'bands':0,'scored_rows':0,'emitted_rows':0,'attention_pairs':0,'index_visible_pairs':0,'index_rectangle_pairs':0} for i in range(40)]
components=collections.Counter();roles=collections.defaultdict(lambda: {'flops':0,'rows':0,'bindings':[]})
def add(role,category,layer,count,mult=1):
 name=f'blk.{layer}.{role}.weight';t=byname.get(name)
 if not t or not count:return
 assert len(t['shape'])>=2
 dots=2*t['shape'][0]*t['shape'][1]*count*mult
 components[category]+=dots;roles[role]['flops']+=dots;roles[role]['rows']+=count
 roles[role]['bindings'].append({'layer':layer,'rows':count,'shape':t['shape'],'type':t['type'],'multiplicity':mult})
def floors(n,r):q,z=divmod(max(0,n),r);return r*q*(q-1)//2+q*(z+1)
def capped(n,r):limit=512*r-1;return floors(min(n,limit),r)+512*max(0,n-limit)
def raw_prefix(n):n=max(0,n);return n*(n+1)//2 if n<=128 else 128*129//2+(n-128)*128
# Independent direct sums verify the arithmetic helpers, not the cone planner.
for ratio in (1,2):
 for n in (0,1,2,127,512,1025,2047):
  assert floors(n,ratio)==sum(i//ratio for i in range(1,n+1))
  assert capped(n,ratio)==sum(min(512,i//ratio) for i in range(1,n+1))
for layer,pos,band,first,count,kv,floor in intervals:
 r=rows[layer];r['bands']+=1;r['kv_only_rows' if kv else 'full_rows']+=count
for layer,r in enumerate(rows):
 full=r['full_rows'];allrows=full+r['kv_only_rows'];ratio=ratios[layer]
 for role in ['attn_q_a','attn_q_b','attn_output_a','attn_output_b']:add(role,'attention_projections',layer,full)
 add('attn_kv','attention_projections',layer,allrows)
 for role in ['ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp']:add(role,'shared_FFN',layer,full)
 add('ffn_gate_inp','routing_projection',layer,full)
 for role in ['ffn_gate_exps','ffn_up_exps','ffn_down_exps']:add(role,'routed_FFN',layer,full,6)
 add('hc_attn_fn','HC_linear',layer,allrows);add('hc_ffn_fn','HC_linear',layer,full)
 add('engram_kv','Engram_projection',layer,full)
 if layer in sources:
  add('attn_compressor_kv','compressor_projection',layer,allrows)
  add('attn_compressor_gate','compressor_projection',layer,allrows)
for layer,pos,band,first,count,kv,floor in intervals:
 ratio=ratios[layer];r=rows[layer];end=first+count
 if layer in sources:
  emitted=end//ratio-first//ratio;r['emitted_rows']+=emitted
  add('indexer.attn_k','index_key_projection',layer,emitted)
 if kv:continue
 # Query-specific logical causal visibility, not the padded WMMA work issued.
 pairs=raw_prefix(end-floor)-raw_prefix(first-floor)
 if ratio:pairs+=capped(end,ratio)-capped(first,ratio)
 r['attention_pairs']+=pairs;components['attention_QK_PV']+=4*H*D*pairs
 if layer in index_sources:
  scored_first=max(first,ratio*(512+1)-1);scored=max(0,end-scored_first)
  r['scored_rows']+=scored
  add('indexer.attn_q_b','index_query_projection',layer,scored)
  add('indexer.proj','index_query_projection',layer,scored)
  visible=floors(end,ratio)-floors(scored_first,ratio) if scored else 0
  rectangle=scored*(end//ratio)
  r['index_visible_pairs']+=visible;r['index_rectangle_pairs']+=rectangle
  components['indexer_causal_dots']+=2*IH*ID*visible
  components['indexer_rectangle_dots']+=2*IH*ID*rectangle
base={k:v for k,v in components.items() if k not in ('indexer_causal_dots','indexer_rectangle_dots')}
logical_total=sum(base.values())+components['indexer_causal_dots']
result={'scope':f'Per-stream fresh prefix{N}, checkpoint0, chunk{a.chunk_rows}, decoder-cut20,40layers; four streams are4x. Useful dot FLOPs only (FMA=2), no precision/throughput claim.','prompt_tokens':PROMPT,'prefill_tokens':N,'chunk_rows':a.chunk_rows,'streams':STREAMS,'layers':rows,'components':{},'roles':roles,'total_causal_dot_flops':logical_total,'total_rectangle_index_dot_flops':sum(base.values())+components['indexer_rectangle_dots']}
for k,v in components.items():result['components'][k]={'per_stream_flops':v,'four_stream_flops':4*v,'GF_per_prompt_token':v/PROMPT/1e9,'required_TFps_at1600':v/PROMPT*1600/1e12}
result['total_GF_per_prompt_token']=logical_total/PROMPT/1e9;result['required_causal_dot_TFps_at1600']=logical_total/PROMPT*1600/1e12
# Separate final ordinary one-token target step, after prefix publication.
final=collections.Counter()
for layer in range(40):
 for role in ['attn_q_a','attn_q_b','attn_kv','attn_output_a','attn_output_b','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp','ffn_gate_inp','hc_attn_fn','hc_ffn_fn','engram_kv']:
  t=byname.get(f'blk.{layer}.{role}.weight')
  if t:final['dense_and_HC']+=2*t['shape'][0]*t['shape'][1]
 for role in ['ffn_gate_exps','ffn_up_exps','ffn_down_exps']:
  t=byname[f'blk.{layer}.{role}.weight'];final['routed']+=12*t['shape'][0]*t['shape'][1]
 if layer in sources:
  for role in ['attn_compressor_kv','attn_compressor_gate','indexer.attn_k']:
   t=byname.get(f'blk.{layer}.{role}.weight')
   if t:final['dense_and_HC']+=2*t['shape'][0]*t['shape'][1]
 if layer in index_sources:
  for role in ['indexer.attn_q_b','indexer.proj']:
   t=byname[f'blk.{layer}.{role}.weight'];final['dense_and_HC']+=2*t['shape'][0]*t['shape'][1]
  final['indexer']+=2*IH*ID*(PROMPT//ratios[layer])
 final['attention']+=4*H*D*(128+(512 if ratios[layer] else 0))
head=byname['output.weight'];final['full_dense_vocabulary_reference']=2*head['shape'][0]*head['shape'][1]
result['final_one_token_per_stream_flops']=final
result['final_step_no_vocab_GF']=sum(v for k,v in final.items() if k!='full_dense_vocabulary_reference')/1e9
result['final_vocabulary_note']='Dense full-head reference only: configured binary vocabulary uses bit-packed operations, so not charged as measured BF16 FLOPs.'
pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
for k,v in result['components'].items():print(f'{k:26} {v["GF_per_prompt_token"]:.9f} GF/token {v["four_stream_flops"]:,} four-stream FLOPs')
print('TOTAL',result['total_GF_per_prompt_token'],'GF/token',result['required_causal_dot_TFps_at1600'],'TF/s at1600')
print('ROW_COUNTS',[(r['layer'],r['full_rows'],r['kv_only_rows']) for r in rows])
