from pathlib import Path
import hashlib,json
root=Path('/home/llm-server/ds41-adaptive-runtime/runtime/deps/llama.cpp/ggml/src/ggml-cuda')
hc=(root/'ds4-hc.cu').read_text();norm=(root/'norm.cu').read_text()
def function(text,start):
 a=text.index(start);b=text.index('{',a);depth=1;i=b+1
 while depth:
  depth+=(text[i]=='{')-(text[i]=='}');i+=1
 return text[a:i]+'\n'
parts=['#include "common.cuh"\n',hc[hc.index('#define DS4_HC_SINKHORN_EPS'):hc.index('template<int NHC>\nstatic __global__ void ds4_hc_pre_mix_kernel_t')],function(hc,'static __global__ void ds4_hc_post_vec4_kernel'),function(hc,'static __global__ void ds4_hc_collapse_kernel'),function(norm,'template <int block_size, bool do_multiply = false, bool do_add = false, bool do_q8 = false>')]
p=Path(__file__).parent/'reference.cuh';p.write_text('\n'.join(parts));(p.parent/'source-hashes.json').write_text(json.dumps({str(root/f):hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['ds4-hc.cu','norm.cu','common.cuh']},indent=2)+'\n')
