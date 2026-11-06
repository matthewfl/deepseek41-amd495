import csv,json,sys,collections,re
from pathlib import Path
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from analyze_profile import union_ns
p=Path(__file__).resolve().parent
summary=json.loads((p/'control128k/summary.json').read_text())
streams=[json.loads(f.read_text()) for f in sorted((p/'control128k').glob('stream-*.json'))]
a=int(min(s['request_started_monotonic'] for s in streams)*1e9)
b=int(max(s['request_started_monotonic']+s['time_to_first_token_s'] for s in streams)*1e9)
# SDK timestamp source was previously identified as CLOCK_BOOTTIME.
# Bracket fresh readings rather than assuming MONOTONIC equivalence.
cal=[json.loads((p/name).read_text()) for name in ['query-clock-before.json','query-clock-after.json']]
offset=sum(c['offset_ns'] for c in cal)//2
clock_error=max(c['error_ns'] for c in cal)+abs(cal[1]['offset_ns']-cal[0]['offset_ns'])//2
a+=offset;b+=offset
def family(n):
 for regex,label in [(r'mmb_routed_glu_kernel','expert_GU'),(r'mmb_routed_kernel','expert_down'),(r'native_gate_up|native_project|native_hidden','native_FFN'),(r'bulk_|mm_ids_helper|build_desc','expert_prep_combine'),(r'prefill_capture','journal_capture'),(r'ds4_prefill_two_pass::.*qk','attention_QK'),(r'ds4_prefill_two_pass::.*softmax','attention_softmax'),(r'ds4_prefill_two_pass::.*pv','attention_PV'),(r'ds4_prefill_two_pass::.*pack','attention_Qpack'),(r'ds41_prefill_fused64::inverse_rope','attention_inverseRoPE'),(r'ds41_prefill_fused64::kernel','attention_fused'),(r'flash_attn|indexed_attn','attention'),(r'indexer','indexer'),(r'top_k|topk','selection'),(r'hc_|hc_boundary|stagger','hyperconnections'),(r'Cijk_|Tensile|gemm','dense_GEMM'),(r'dequant|quantize|convert|cast','conversion'),(r'copy|cpy|fill','copy_fill'),(r'rms_norm|layer_norm','normalization'),(r'rope','rope')]:
  if re.search(regex,n,re.I):return label
 return 'other_unclassified'
events=[];groups=collections.defaultdict(list);names=collections.defaultdict(lambda:[0,0])
with (p/'sdk/cohort-prefill128k4_kernel_trace.csv').open() as f:
 for r in csv.DictReader(f):
  x=max(a,int(r['Start_Timestamp']));y=min(b,int(r['End_Timestamp']))
  if x>=y:continue
  n=r['Kernel_Name'];events.append((x,y));groups[family(n)].append((x,y));names[n][0]+=1;names[n][1]+=y-x
busy=union_ns(sorted(events))
report={'scope':'Actual four fresh128K prompts, instrumented synchronized2048 shared-arena path; profile overhead not yet quantified','clock':{'sdk_source':'CLOCK_BOOTTIME (prior SDK source calibration)','query_source':'CLOCK_MONOTONIC','translation_offset_ns':offset,'boundary_uncertainty_ns':clock_error,'fresh_brackets':cal},'begin_ns':a,'end_ns':b,'wall_s':(b-a)/1e9,'aggregate_fresh_tps':summary['aggregate_fresh_prefill_tokens_per_s'],'kernel_count':len(events),'gpu_interval_union_s':busy/1e9,'gpu_uncovered_wall_s':(b-a-busy)/1e9,'families':{k:{'count':len(v),'sum_s':sum(y-x for x,y in v)/1e9,'union_s':union_ns(sorted(v))/1e9} for k,v in groups.items()},'top_kernels':[{'name':k,'count':v[0],'sum_s':v[1]/1e9} for k,v in sorted(names.items(),key=lambda kv:kv[1][1],reverse=True)[:45]],'limitations':['Kernel interval occupancy is not hardware utilization or critical path.','Family sums may overlap; GPU union is the occupied wall measure.','Name-only dense attribution may include Engram and shared-expert projections.','Profile perturbation not yet quantified with matching unprofiled16k control.']}
(p/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='top_kernels'},indent=2))
print('\nTOP KERNELS')
for r in report['top_kernels'][:15]:print(round(r['sum_s'],3),r['count'],r['name'][:150])
