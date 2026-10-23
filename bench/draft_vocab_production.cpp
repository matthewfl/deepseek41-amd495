// Production fused-head binding/oracle screen; no model backend or target changes.
#include "common/dspark_head.h"
#include "common/ddtree.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>
using namespace luce::common;
static void require(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static void read(const char*p,uint64_t off,void*x,size_t n){std::ifstream f(p,std::ios::binary);f.seekg(off);require(bool(f.read(static_cast<char*>(x),n)),"short payload read");}
static void load_tensor(const char*p,gguf_context*g,ggml_context*h,const char*name,ggml_tensor*dst){
 auto*src=ggml_get_tensor(h,name);require(src&&src->type==dst->type&&ggml_nbytes(src)==ggml_nbytes(dst),"Markov descriptor mismatch");
 std::vector<char>bytes(ggml_nbytes(src));read(p,gguf_get_data_offset(g)+gguf_get_tensor_offset(g,gguf_find_tensor(g,name)),bytes.data(),bytes.size());ggml_backend_tensor_set(dst,bytes.data(),0,bytes.size());
}
int main(int argc,char**argv){try{
 const bool real=argc==5;require(argc==1||real,"usage: draft-vocab-production [HEAD.bf16 HIDDEN.f32 MTP.gguf SEED]");
 auto*backend=ggml_backend_cuda_init(0);require(backend,"HIP backend unavailable");
 auto*ctx=ggml_init({size_t(2)<<20,nullptr,true});require(ctx,"weight metadata");
 const int dim=5120,vocab=real?129280:4096,rank=256;
 DraftWeights dw{};dw.n_embd=dim;dw.dspark.enabled=true;dw.dspark.markov_rank=rank;dw.dspark.vocab_size=vocab;
 auto*head=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,dim,vocab);
 dw.dspark.markov_w1=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
 dw.dspark.markov_w2=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
 dw.dspark.confidence_dim=dim;
 dw.dspark.confidence_w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,dim,1);
 dw.dspark.confidence_b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
 auto*packed=ggml_ds41_vocab_pack(ctx,head);auto*pg=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(pg,packed);
 auto*buf=ggml_backend_alloc_ctx_tensors(ctx,backend);require(buf,"single weights owner allocation");
 std::vector<float>zero_conf(dim,0.f);
 ggml_backend_tensor_set(dw.dspark.confidence_w,zero_conf.data(),0,dim*sizeof(float));
 ggml_backend_tensor_set(dw.dspark.confidence_b,zero_conf.data(),0,sizeof(float));
 std::vector<float>hidden(size_t(6)*dim,0.f);int seed=real?std::atoi(argv[4]):3;
 if(real){
  std::vector<char>bytes(ggml_nbytes(head));read(argv[1],0,bytes.data(),bytes.size());ggml_backend_tensor_set(head,bytes.data(),0,bytes.size());std::vector<char>().swap(bytes);
  read(argv[2],0,hidden.data()+dim,5*dim*sizeof(float));
  ggml_context*headers=nullptr;gguf_init_params ip{};ip.no_alloc=true;ip.ctx=&headers;auto*g=gguf_init_from_file(argv[3],ip);require(g,"MTP metadata");
  load_tensor(argv[3],g,headers,"dflash.dspark.markov.w1",dw.dspark.markov_w1);
  load_tensor(argv[3],g,headers,"dflash.dspark.markov.w2",dw.dspark.markov_w2);gguf_free(g);ggml_free(headers);
 }else{
  std::vector<ggml_bf16_t>base(size_t(dim)*vocab,ggml_fp32_to_bf16(1.f));
  std::fill(base.end()-dim,base.end(),ggml_fp32_to_bf16(-1.f));
  ggml_backend_tensor_set(head,base.data(),0,base.size()*2);
  std::vector<ggml_bf16_t>w1(size_t(rank)*vocab),w2(w1.size());
  for(int row=0;row<vocab;++row)w1[size_t(row)*rank]=ggml_fp32_to_bf16(1.f);
  // The biased winner is the STRICT base-score loser, outside a 1024-row
  // base shortlist. Omitting bias at either selection or rerank must fail.
  w2[size_t(vocab-1)*rank]=ggml_fp32_to_bf16(16384.f);
  w1[size_t(vocab-1)*rank]=ggml_fp32_to_bf16(0.f);
  w1[size_t(vocab-1)*rank+1]=ggml_fp32_to_bf16(1.f);
  w2[size_t(17)*rank+1]=ggml_fp32_to_bf16(16384.f);
  ggml_backend_tensor_set(dw.dspark.markov_w1,w1.data(),0,w1.size()*2);ggml_backend_tensor_set(dw.dspark.markov_w2,w2.data(),0,w2.size()*2);
  for(size_t i=dim;i<hidden.size();++i)hidden[i]=1.f;
 }
 require(ggml_backend_graph_compute(backend,pg)==GGML_STATUS_SUCCESS,"pack compute");ggml_backend_synchronize(backend);packed->op=GGML_OP_NONE;packed->src[0]=nullptr;
 auto run=[&](int q,int k,std::vector<int32_t>&ids,int output_mode=0){std::vector<float>m,c;
  require(dspark_markov_correct_greedy_chain_fused(dw,backend,head,hidden.data(),q,seed,ids,output_mode==2?&c:nullptr,output_mode==2?hidden.data():nullptr,output_mode==1?&m:nullptr,k?packed:nullptr,k),"fused head compute");
  if(!real)for(size_t i=1;i<ids.size();++i)if(ids[i]!=(i%2?vocab-1:17)) {
   std::fprintf(stderr,"synthetic mismatch q=%d candidates=%d output_mode=%d depth=%zu expected=%d got=%d\n",q,k,output_mode,i,int(i%2?vocab-1:17),ids[i]);
   require(false,"biased selection/rerank and ordered IDs");
  }
  if(output_mode==2){require(c.size()==size_t(q-1),"confidence fallback outputs");for(float x:c)require(x==0.5f,"confidence value");}
 };
 for(int q:{2,3,5}){
  std::vector<int32_t>gold;run(q,0,gold);
  for(int k:{1024,4096}){
   std::vector<int32_t>ids;run(q,k,ids);
   const auto builds=dspark_chain_graph_build_count();std::vector<int32_t>repeat;run(q,k,repeat);
   require(repeat==ids&&dspark_chain_graph_build_count()==builds,"same-mode ID transport/cache reuse");
   int hits=0;for(int i=1;i<q;++i)hits+=ids[i]==gold[i];
   std::printf("{\"q\":%d,\"candidates\":%d,\"production_chain_matches\":%d,\"positions\":%d,\"gold\":[",q,k,hits,q-1);
   for(int i=0;i<q;++i)std::printf("%s%d",i?",":"",gold[i]);std::printf("],\"proposal\":[");for(int i=0;i<q;++i)std::printf("%s%d",i?",":"",ids[i]);std::puts("]}");
   // Output requirements force the original full-head path.
   std::vector<int32_t>margin_ids;run(q,k,margin_ids,1);require(margin_ids==gold,"margin fallback");
   std::vector<int32_t>confidence_ids;run(q,k,confidence_ids,2);require(confidence_ids==gold,"confidence fallback");
  }
  std::vector<int32_t>off_again;run(q,0,off_again);require(off_again==gold,"1024/4096/OFF cache toggle");
 }
 for(int k:{0,1024,4096}){
  std::vector<int32_t>ids;run(3,k,ids);auto begin=std::chrono::steady_clock::now();const int n=20;for(int i=0;i<n;++i)run(3,k,ids);
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/n;
  std::printf("{\"q\":3,\"candidates\":%d,\"production_fused_component_wall_ms\":%.6f,\"repetitions\":%d}\n",k,ms,n);
 }
 dspark_release_thread_runtime_cache();ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_free(backend);return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
