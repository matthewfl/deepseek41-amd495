#!/usr/bin/env python3
"""SOURCE ONLY: frozen global selector consumer versus per-CTA LDS tables.

Emits one private control and build plan; deliberately never builds or runs.
"""
import pathlib,json,hashlib,shutil
repo=pathlib.Path(__file__).resolve().parents[1];cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-codebook-gu-v2';out=cache/'iq2-selector-codebook-lds-source-v1';out.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((old/'plan.json').read_text())
for f,key in [('selector-gu.cu','source_sha256'),('fixture.inc','fixture_sha256'),('selector-codebooks.inc','codebooks_sha256')]:assert sha(old/f)==p[key]
s=(old/'selector-gu.cu').read_text();h=(old/'fixture.inc').read_text()
a=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>\n__device__ __forceinline__ void selector_codebook_tile_gemm_glu');b=s.index('\n__global__ void __launch_bounds__(256,1) selector_codebook_gu(',a)
helper=s[a:b].replace('selector_codebook_tile_gemm_glu','selector_codebook_lds_tile_gemm_glu')
needle='uint16_t * Bs, const float limit,';assert helper.count(needle)==1
helper=helper.replace(needle,'uint16_t * Bs, const float limit, const uint4 * __restrict__ selector_lds, const uint4 * __restrict__ sign_lds,')
helper=helper.replace('const uint4 selectors=iq2_selector_grid[','const uint4 selectors=selector_lds[').replace('const uint4 signs=iq2_selector_sign[','const uint4 signs=sign_lds[')
assert 'iq2_selector_grid[' not in helper and 'iq2_selector_sign[' not in helper
# Exact pure helper difference is only two read bases plus the added arguments/name.
normalized=helper.replace('selector_codebook_lds_tile_gemm_glu','selector_codebook_tile_gemm_glu').replace(' const uint4 * __restrict__ selector_lds, const uint4 * __restrict__ sign_lds,','').replace('selectors=selector_lds[','selectors=iq2_selector_grid[').replace('signs=sign_lds[','signs=iq2_selector_sign[')
assert normalized==s[a:b]
wstart=b;wend=s.index('\n#include "',wstart);wrapper=s[wstart:wend].replace('selector_codebook_gu','selector_codebook_lds_gu').replace('ds41_selector_codebook_','ds41_selector_codebook_lds_').replace('selector_codebook_tile_gemm_glu','selector_codebook_lds_tile_gemm_glu')
needle=' const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;';assert wrapper.count(needle)==1
wrapper=wrapper.replace(needle,''' __shared__ __align__(16) uint4 selector_lds[256],sign_lds[128];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 // Uniform sentinel return precedes copy/publication; all remaining256threads participate.
 selector_lds[threadIdx.x]=iq2_selector_grid[threadIdx.x];
 if(threadIdx.x<128)sign_lds[threadIdx.x]=iq2_selector_sign[threadIdx.x];
 __syncthreads();''')
assert wrapper.count('m0,cnt,ag,au,bs,limit);')==1;wrapper=wrapper.replace('m0,cnt,ag,au,bs,limit);','m0,cnt,ag,au,bs,limit,selector_lds,sign_lds);')
# Keep canonical and global consumer unchanged and add a third independently checked output.
h=h.replace('reference(count*4),referenceh(count*2);','reference(count*4),referenceh(count*2),ldsout(count*4),ldsh(count*2);')
oldelse='  else CK(ds41_selector_codebook_launch';assert h.count(oldelse)==1;h=h.replace(oldelse,'  else if(arm==1) CK(ds41_selector_codebook_launch')
line=next(x for x in h.splitlines() if 'else if(arm==1)' in x);ldscall=line.replace('else if(arm==1)','else').replace('ds41_selector_codebook_launch','ds41_selector_codebook_lds_launch').replace('(float*)cand.p','(float*)ldsout.p').replace('(uint16_t*)ch.p','(uint16_t*)ldsh.p');h=h.replace(line,line+'\n'+ldscall)
h=h.replace('for(int arm=0;arm<2;arm++){hipFuncAttributes','for(int arm=0;arm<3;arm++){hipFuncAttributes').replace('const void*fn=arm?ds41_selector_codebook_function():','const void*fn=arm==2?ds41_selector_codebook_lds_function():arm==1?ds41_selector_codebook_function():')
h=h.replace('full_equal(bh.p,ch.p,count*2,"canonical_vs_selector_full_hidden");','full_equal(bh.p,ch.p,count*2,"canonical_vs_selector_full_hidden");full_equal(bh.p,ldsh.p,count*2,"canonical_vs_LDSselector_full_hidden");')
h=h.replace('for(uint16_t x:v){','for(uint16_t x:v){') # Existing finite checks on global; exact equality transfers to LDS.
h=h.replace('for(void*p:{base.p,cand.p,reference.p})','for(void*p:{base.p,cand.p,reference.p,ldsout.p})').replace('for(void*p:{bh.p,ch.p,referenceh.p})','for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})')
h=h.replace('launch(0);launch(1);launch(0,true);','launch(0);launch(1);launch(2);launch(0,true);')
h=h.replace('full_equal(base.p,cand.p,count*4,"canonical_vs_selector_F32_poisoned");','full_equal(base.p,cand.p,count*4,"canonical_vs_selector_F32_poisoned");full_equal(base.p,ldsout.p,count*4,"canonical_vs_LDSselector_F32_poisoned");')
# Only the timing/warmup loop remaps two diagnostic arms:0global,1LDS.
start=h.index(' auto sustained=');end=h.index(' hidden_check("after_timing");',start);block=h[start:end];assert block.count('launch(arm);')==1;block=block.replace('launch(arm);','launch(arm+1);');h=h[:start]+block+h[end:]
h=h.replace('PASS canonical IQ2 GU same','PASS canonical/global/LDS IQ2 GU same');assert h.count('launch(2);')==2
(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc')
s=s[:wend]+'\n'+helper+'\n'+wrapper+'\n#include "'+str(out/'fixture.inc')+'"\n';s=s.replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(s)
cmd=[v.replace(str(old),str(out)) for v in p['compile']];link=[v.replace(str(old),str(out)) for v in p['link']]
plan={'SOURCE_ONLY':True,'build_executed':False,'GPU_executed':False,'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'frozen_v2_source_sha256':p['source_sha256'],'frozen_v2_DSO_pins':p['DSO_hashes'],'pure_helper_change':'two codebook read bases only; normalization assertion passes','control':'all3 arms canonical/global/LDS full poisonedF32/BF16 exact toCPUexpandedreference; unchangedCPUdecode+FP64+7immutables; timingonlyglobalvsLDS matched3swarmup andABBAx2 >=1seventwindows q128/q341','copy':'afteruniformsentinel guard;256uint4selector+128uint4sign=6144B;oneCTApublicationbarrier charged eachkernel','expected_LDS':61440,'necessary_two_WG_LDS_bytes':122880,'WGP_LDS_capacity':131072,'ISA_required':'16globalb128 lookup instructions replaced16ds_read_b128 in steadydecode; tableglobalcopyprologueonly;235VALUconsumer/16staticWMMA/order unchanged; naturalVGPRallocationnotworse/private0/spill0; noatomics; actualcompilerloweringmustbeinspected','restriction':'NO BUILD/GPU until parent authorization following wholeFFN result; no tile/padding/prefetch variant'}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('SOURCE ONLY',out)
