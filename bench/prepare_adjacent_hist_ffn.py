"""Prepare fixed current-DSO adjacent cohort control; no GPU execution."""
from pathlib import Path
import json,hashlib,heapq,struct,shutil,subprocess
root=Path(__file__).resolve().parents[1];main=Path('/home/llm-server/ds41-adaptive-runtime');out=Path('/home/llm-server/.cache/ds41-runs/adjacent-hist-ffn-v1');out.mkdir(exist_ok=True)
hist=main.parent/'ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1/route-histograms'
def assign(counts):
 heap=[(-n,i) for i,n in enumerate(counts) if n];heapq.heapify(heap);ids=[]
 for _ in range(sum(counts)//6):
  batch=[heapq.heappop(heap) for _ in range(6)];assert len({i for n,i in batch})==6
  for n,i in batch:
   ids.append(i)
   if n+1:heapq.heappush(heap,(n+1,i))
 assert not heap
 from collections import Counter
 assert [Counter(ids)[i] for i in range(384)]==counts
 return ids
pins={};cases=[]
for layer in [0,8,14,20]:
 a,b=[json.loads((hist/f'band{band}-layer{layer}.json').read_text()) for band in [126976,129024]]
 assert a['tokens']==8192 and b['tokens']==8188 and a['formats']==b['formats'] and a['epoch']==b['epoch']
 data=bytes(a['formats'])
 for x in [a,b]:
  ids=assign(x['expert_counts']);data+=struct.pack('<'+str(len(ids))+'i',*ids)
  f=hist/f"band{x['band_anchor']}-layer{layer}.json"
  if f.exists():pins[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
 f=out/f'layer{layer}.bin';f.write_bytes(data);pins[str(f)]=hashlib.sha256(data).hexdigest()
 cases.append({'layer':layer,'epoch':a['epoch'],'tokens':[8192,8188],'native_routes':[a['native_routes'],b['native_routes']],'native_experts':a['formats'].count(4)})
# Reuse maintained weight construction and original authentic six-address loader.
s=(root/'bench/prefill_ffn_four_chunks.cpp').read_text();a=s.index('    std::mt19937 rng(495);');b=s.index('    printf("PRECISION',a);weights=s[a:b];weights=weights.replace('    size_t native_bytes = 0;','    const auto compact_ptr=ptr;\n    size_t native_bytes = 0;');weights+='    const auto native_ptr=ptr;\n';(out/'weights.inc').write_text(weights)
libs=out/'lib';libs.mkdir(exist_ok=True)
for f in (Path('/home/llm-server/.cache/ds41-runs/profile-128k-sizing-v1/lib')).iterdir():
 if f.is_symlink():
  p=libs/f.name
  if not p.exists():p.symlink_to(f.readlink())
 elif f.is_file():shutil.copy2(f,libs/f.name)
for n in ['ggml','ggml-base','ggml-cpu','ggml-hip']:
 p=libs/f'lib{n}.so'
 if not p.exists():p.symlink_to(f'lib{n}.so.0')
for f in libs.iterdir():
 if f.is_file():pins[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
cmd=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','-DGGML_USE_HIP','--offload-arch=gfx1151','-std=c++20','-I'+str(root/'runtime/deps/llama.cpp/ggml/src'),'-I'+str(root/'runtime/deps/llama.cpp/ggml/include'),'-I'+str(out),str(root/'bench/adjacent_hist_ffn.cpp'),'-L'+str(libs),'-Wl,-rpath,'+str(libs),'-lggml','-lggml-base','-lggml-hip','-o',str(out/'fixture')]
plan={'compile':cmd,'cases':cases,'pins':pins,'histograms':str(hist),'gate':'both rounds >=1.10x layer0 and14; layer20 regression control','scope':'complete routed GGML bulk operator; precomputed shared input same; synthetic compact payload/input, authentic native payload mapping; reconstructed per-token IDs preserve historical adjacent counts, not actual activations/versions','rows':{'baseline':[8192,8188],'joined':16380},'production_modified':False}
(out/'plan.json').write_text(json.dumps(plan,indent=2));print(out)
