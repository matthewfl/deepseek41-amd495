from pathlib import Path
import re,json
p=Path('/home/llm-server/.cache/ds41-runs/adjacent-hist-ffn-v1');log=(p/'qualification.log').read_text();records=[]
for line in log.splitlines():
 if line.startswith('RESULT '):
  x=dict(re.findall(r'(\w+)=([^ ]+)',line));x={k:float(v) for k,v in x.items()};x['layer']=int(x['layer']);x['round']=int(x['round']);x['two_nominal_TFs']=x['useful_TFLOPs']/(x['two_ms']/1000);x['joined_nominal_TFs']=x['useful_TFLOPs']/(x['joined_ms']/1000);records.append(x)
assert len(records)==8
passed=all(x['speedup']>=1.10 for x in records if x['layer'] in [0,14]);assert not passed
result={'correctness':'PASS; four layers full pre/post poisoned capture-replay output arrays bitexact; boundary rows/source/all payload checks passed; GDB normal exit','performance_gate_pass':passed,'gate':'layer0 and14 >=1.10x in BOTH rounds','records':records,'scope':'complete routed GGML bulk primitive including packing/scatter and same precomputed shared contribution. Shared dense FFN arithmetic, router, attention, HC, graph construction and model startup excluded. Synthetic compact weights/activations/shared; reconstructed IDs preserve historical adjacent counts/formats, authentic native payload mapping. Operator TPS not server TPS.','decision':'No production4096 profile expansion justified by this gate; current BN128 larger cohort modestly faster only.'}
(p/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
