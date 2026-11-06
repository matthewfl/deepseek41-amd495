#!/usr/bin/env python3
"""Source gate against frozen qualified helper and unchanged canonical fallback."""
from pathlib import Path
import re,json,hashlib,subprocess
repo=Path(__file__).resolve().parents[1];base=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda';s=(base/'mmb.cu').read_text();old=subprocess.check_output(['git','-C',str(repo),'show','8737a18f:runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu'],text=True);q=Path.home()/'.cache/ds41-runs/iq2-selector-scale-reuse-varying-v2';qp=json.loads((q/'plan.json').read_text());qualified=(q/'selector-gu.cu').read_text();assert hashlib.sha256(qualified.encode()).hexdigest()==qp['source_sha256']
def extract(text,name,end):
 at=text.index(name+'(');a=text.rfind('template <',0,at);b=text.index(end,at);return text[a:b]
def matching(text,a):
 depth=0
 for j in range(a,len(text)):
  depth+=(text[j]=='{')-(text[j]=='}')
  if not depth:return j
 raise AssertionError('unclosed')
def project(text,value):
 marker='if constexpr (IQ2_SELECTOR)'
 while marker in text:
  a=text.index(marker);b=text.index('{',a);e=matching(text,b);j=e+1
  while text[j].isspace():j+=1
  assert text[j:j+4]=='else';c=text.index('{',j);d=matching(text,c);text=text[:a]+text[(b+1 if value else c+1):(e if value else d)]+text[d+1:]
 return text
normalize=lambda x:re.sub(r'\s+','',re.sub(r'//[^\n]*','',x))
h=extract(s,'mmb_tile_gemm_glu','\ntemplate <');h=h.replace('bool IQ2_SELECTOR = false, ','');h=re.sub(r'    static_assert\(!IQ2_SELECTOR.*?;\n','',h,flags=re.S)
canonical=extract(old,'mmb_tile_gemm_glu','\ntemplate <');assert normalize(project(h,False))==normalize(canonical)
qh=extract(qualified,'selector_scale_reuse_tile_gemm_glu','\n__global__ void __launch_bounds__(256,1)').replace('selector_scale_reuse_tile_gemm_glu','mmb_tile_gemm_glu');assert normalize(project(h,True))==normalize(qh)
wrapper=extract(s,'mmb_routed_glu_kernel','\n// Keep canonical wrapper');oldwrapper=extract(old,'mmb_routed_glu_kernel','\n// F32 x F32');assert normalize(wrapper)==normalize(oldwrapper)
candidate=extract(s,'mmb_iq2_selector_routed_glu_kernel','\n// F32 x F32').replace('mmb_iq2_selector_routed_glu_kernel','mmb_routed_glu_kernel').replace('WTYPE, true, DS4, true>','WTYPE, true, DS4>');assert normalize(candidate)==normalize(oldwrapper)
header=(base/'mmb-iq2-selector-tables.cuh').read_text();original=(q/'selector-codebooks.inc').read_text();assert header[header.index('static const __device__'):]==original
bulk=(base/'mmb-ds41-bulk.cuh').read_text();assert 'if (inter == 2304 && dim == 5120)' in bulk
print(json.dumps({'status':'PASS','canonical_helper_false_projection_exact':True,'qualified_cached_helper_true_projection_exact':True,'canonical_wrapper_exact':True,'candidate_wrapper_only_name_helper_specialization':True,'immutable_tables_qualified_bytes_exact':True,'table_bytes':6144,'source_only':True},indent=2))
