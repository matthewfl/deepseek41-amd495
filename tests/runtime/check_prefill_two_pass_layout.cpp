#include "ggml.h"
#include "ggml-ds41-prefill-two-pass.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
int main(){
 auto*c=ggml_init({128*ggml_tensor_overhead(),nullptr,true});assert(c);
 for(int tokens:{1024,2048})for(bool permuted:{false,true}){
  auto*q=permuted?ggml_permute(c,ggml_new_tensor_3d(c,GGML_TYPE_F32,512,64,tokens),0,2,1,3):ggml_new_tensor_3d(c,GGML_TYPE_F32,512,tokens,64);
  auto*k=ggml_new_tensor_3d(c,GGML_TYPE_F16,512,tokens+128+33280,1);
  auto*top=ggml_new_tensor_2d(c,GGML_TYPE_I32,512,tokens);
  auto*sink=ggml_new_tensor_1d(c,GGML_TYPE_F32,64);
  auto*op=ggml_flash_attn_ext(c,q,k,k,nullptr,.0441941738f,0,0);
  ggml_flash_attn_ext_add_sinks(op,sink);
  ggml_flash_attn_ext_set_ds4_sparse(op,tokens+128,128,-512,32);
  ggml_flash_attn_ext_set_ds4_indexer_topk(op,top);
  ggml_flash_attn_ext_set_ds4_inverse_rope(op,65536,10000,1,0,1,32,1,4096,true);
  ggml_flash_attn_ext_set_ds4_causal_ratio(op,2);
  assert(ggml_ds41_prefill_two_pass_eligible(op));
  auto bad=*op;bad.src[4]=nullptr;assert(!ggml_ds41_prefill_two_pass_eligible(&bad));
  auto qs=*q;qs.nb[1]+=16;bad=*op;bad.src[0]=&qs;assert(!ggml_ds41_prefill_two_pass_eligible(&bad));
  bad=*op;bad.src[9]=top;assert(!ggml_ds41_prefill_two_pass_eligible(&bad));
  bad=*op;bad.src[2]=ggml_dup_tensor(c,k);assert(!ggml_ds41_prefill_two_pass_eligible(&bad));
  bad=*op;bad.op_params[5]=-1024;assert(!ggml_ds41_prefill_two_pass_eligible(&bad));
 }
 const auto a=ggml_ds41_prefill_two_pass_layout(1024);assert(a.score==0&&a.query==167772160&&a.probability==a.query&&a.denominator==251658240&&a.bytes==251920384);
 const auto b=ggml_ds41_prefill_two_pass_layout(2048);assert(b.query==335544320 && b.probability==b.query && b.denominator==503316480 && b.bytes==503840768);
 assert(b.query+2048u*64*512*2<=b.denominator);
 assert(a.query+1024u*64*512*2<=a.denominator);
 for(size_t n:{size_t(0),size_t(6),size_t(512),size_t(2049),SIZE_MAX})assert(!ggml_ds41_prefill_two_pass_layout(n).bytes);
 ggml_free(c);puts("PASS actual token/head-major metadata eligibility, malformed guards and exact aliased pool layout");
}
