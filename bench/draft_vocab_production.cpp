// Production fused-head binding/oracle screen; no model backend or target changes.
#include "common/dspark_head.h"
#include "common/ddtree.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <regex>
#include <sstream>
#include <chrono>
#include <cmath>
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
 const bool real=argc==5||argc==6||argc==7;
 const bool stream=real && std::strcmp(argv[3],"--stream-batch")==0;
 const bool batch=real && (stream || std::strcmp(argv[3],"--batch")==0);
 require(argc==1||real,"usage: draft-vocab-production [HEAD.bf16 HIDDEN.f32 MTP.gguf SEED] or HEAD.bf16 MTP.gguf {--batch|--stream-batch} MANIFEST.json [0|1024|4096] [stream-width3|4]");
 int stream_candidates=1024;
 if(argc>=6){
  require(stream,"candidate argument requires --stream-batch");char*end=nullptr;
  const long value=std::strtol(argv[5],&end,10);
  require(end!=argv[5]&&*end==0&&(value==0||value==1024||value==4096),"candidates must be 0, 1024 or 4096");
  stream_candidates=int(value);
 }
 int stream_width=3;
 if(argc==7){require(stream,"width argument requires --stream-batch");
  require(std::strcmp(argv[6],"3")==0||std::strcmp(argv[6],"4")==0,"stream width must be3 or4");stream_width=std::atoi(argv[6]);}
 auto*backend=ggml_backend_cuda_init(0);require(backend,"HIP backend unavailable");
 auto*ctx=ggml_init({size_t(2)<<20,nullptr,true});require(ctx,"weight metadata");
 const int dim=5120,vocab=real?129280:4096,rank=256;
 DraftWeights dw{};dw.n_embd=dim;dw.dspark.enabled=true;dw.dspark.markov_rank=rank;dw.dspark.vocab_size=vocab;
 auto*head=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,dim,vocab);
 dw.dspark.markov_w1=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
 dw.dspark.markov_w2=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,rank,vocab);
 dw.dspark.confidence_dim=stream?dim+rank:dim;
 dw.dspark.confidence_w=ggml_new_tensor_2d(ctx,stream?GGML_TYPE_BF16:GGML_TYPE_F32,dw.dspark.confidence_dim,1);
 dw.dspark.confidence_b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1);
 auto*packed=ggml_ds41_vocab_pack(ctx,head);auto*pg=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(pg,packed);
 auto*buf=ggml_backend_alloc_ctx_tensors(ctx,backend);require(buf,"single weights owner allocation");
 std::vector<float>zero_conf(dw.dspark.confidence_dim,0.f);
 if(!stream)ggml_backend_tensor_set(dw.dspark.confidence_w,zero_conf.data(),0,dim*sizeof(float));
 ggml_backend_tensor_set(dw.dspark.confidence_b,zero_conf.data(),0,sizeof(float));
 std::vector<float>hidden(size_t(6)*dim,0.f);int seed=real&&!batch?std::atoi(argv[4]):3;
 if(real){
  std::vector<char>bytes(ggml_nbytes(head));read(argv[1],0,bytes.data(),bytes.size());ggml_backend_tensor_set(head,bytes.data(),0,bytes.size());std::vector<char>().swap(bytes);
  if(!batch)read(argv[2],0,hidden.data()+dim,5*dim*sizeof(float));
  ggml_context*headers=nullptr;gguf_init_params ip{};ip.no_alloc=true;ip.ctx=&headers;auto*g=gguf_init_from_file(batch?argv[2]:argv[3],ip);require(g,"MTP metadata");
  load_tensor(batch?argv[2]:argv[3],g,headers,"dflash.dspark.markov.w1",dw.dspark.markov_w1);
  load_tensor(batch?argv[2]:argv[3],g,headers,"dflash.dspark.markov.w2",dw.dspark.markov_w2);
  if(stream){
   load_tensor(argv[2],g,headers,"dflash.dspark.confidence.weight",dw.dspark.confidence_w);
   load_tensor(argv[2],g,headers,"dflash.dspark.confidence.bias",dw.dspark.confidence_b);
  }
  gguf_free(g);ggml_free(headers);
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
  if(output_mode==2){require(c.size()==size_t(q-1),"confidence outputs");for(float x:c)require(x==0.5f,"confidence value");}
 };
 if(stream) {
  using json=nlohmann::json;
  std::ifstream mf(argv[4]);json manifest;mf>>manifest;
  require(manifest.contains("cases")&&manifest["cases"].is_array()&&!manifest["cases"].empty(),"empty stream manifest");
  for(const auto&entry:manifest["cases"]) {
   const auto directory=std::filesystem::path(entry.at("capture").get<std::string>());
   std::ifstream md(directory/"metadata.json");json metadata;md>>metadata;
   if(metadata.contains("replay")&&metadata["replay"].value("chronological",false))
    require(std::filesystem::equivalent(metadata["replay"].at("effective_draft_model").get<std::string>(),argv[2]),
      "chronological hidden requires matching effective MTP Markov/classifier artifact");
   const auto shape=metadata.at("hidden_shape").get<std::vector<int>>();
   require(metadata.value("forward_success",false)&&metadata.at("embedding_dim")==dim&&
      shape.size()==2&&shape[0]>=stream_width-1&&shape[0]<=5&&shape[1]==dim,"stream capture geometry/success");
   require(metadata.at("position")==entry.at("position"),"stream position mismatch");
   seed=metadata.at("seed_token").get<int>();require(seed>=0&&seed<vocab,"stream seed bounds");
   int32_t noise_seed=-1;auto np=(directory/"noise_ids.i32").string();read(np.c_str(),0,&noise_seed,4);
   require(noise_seed==seed,"stream noise seed mismatch");
   std::fill(hidden.begin(),hidden.end(),0.f);
   std::vector<float>confidence(hidden.size(),0.f);
   auto hp=(directory/"hidden.f32").string(),cp=(directory/"confidence_hidden.f32").string();
   read(hp.c_str(),0,hidden.data()+dim,size_t(shape[0])*dim*4);
   read(cp.c_str(),0,confidence.data()+dim,size_t(shape[0])*dim*4);
   for(float x:hidden)require(std::isfinite(x),"nonfinite stream hidden");
   for(float x:confidence)require(std::isfinite(x),"nonfinite stream confidence hidden");
   std::vector<int32_t>ids;std::vector<float>probabilities;
   const auto begin=std::chrono::steady_clock::now();
   require(dspark_markov_correct_greedy_chain_fused(dw,backend,head,hidden.data(),stream_width,seed,ids,
      &probabilities,confidence.data(),nullptr,stream_candidates?packed:nullptr,stream_candidates),"stream fused head compute");
   const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
   require(ids.size()==size_t(stream_width)&&ids[0]==seed&&probabilities.size()==size_t(stream_width-1),"stream output geometry");
   for(float x:probabilities)require(std::isfinite(x)&&x>=0.f&&x<=1.f,"invalid stream confidence");
   json record={{"kind","stream_head_replay"},{"width",stream_width},{"case",entry.at("name")},
      {"capture",entry.value("source_capture",directory.string())},{"input_hidden_capture",directory.string()},{"position",metadata.at("position")},{"seed_token",seed},
      {"block",shape[0]},{"candidates",stream_candidates},{"component_wall_ms",wall_ms},{"ids",ids},{"probabilities",probabilities},
      {"head",argv[1]},{"mtp",argv[2]},{"manifest",argv[4]},
      {"capture_case_id",entry.value("capture_case_id",std::string())},
      {"scope","reconstructed proposals; no target/gold labels"}};
   std::puts(record.dump().c_str());
  }
 } else if(batch) {
  using json=nlohmann::json;
  std::ifstream mf(argv[4]);json manifest;mf>>manifest;
  require(manifest.contains("cases")&&manifest["cases"].is_array()&&!manifest["cases"].empty(),"empty capture manifest");
  // Independent production-operation logit graph for failure ranks. All head
  // and Markov tensors refer to the SAME immutable weight owner above.
  auto*rc=ggml_init({size_t(2)<<20,nullptr,true});require(rc,"rank metadata");
  auto*rq=ggml_new_tensor_2d(rc,GGML_TYPE_F32,dim,1);ggml_set_input(rq);
  auto*rp=ggml_new_tensor_1d(rc,GGML_TYPE_I32,1);ggml_set_input(rp);
  auto*rb=ggml_mul_mat(rc,dw.dspark.markov_w2,ggml_get_rows(rc,dw.dspark.markov_w1,rp));
  auto*rs=ggml_add(rc,ggml_mul_mat(rc,head,rq),rb);ggml_set_output(rs);
  auto*rg=ggml_new_graph_custom(rc,64,false);ggml_build_forward_expand(rg,rs);
  auto*ra=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));require(ra&&ggml_gallocr_alloc_graph(ra,rg),"rank graph allocation");
  std::vector<float>full_scores(vocab);int totals[2][5]{},hits[2][5]{};int reproduced=0,observed_count=0,case_count=0,observed_prefix_sum=0,q4_eligible=0,q4_extra[2]{};
  for(const auto&entry:manifest["cases"]) {
   const std::string case_name=entry.at("name").get<std::string>();
   const auto directory=std::filesystem::path(entry.at("capture").get<std::string>());
   std::ifstream md(directory/"metadata.json");json metadata;md>>metadata;
   require(metadata.value("forward_success",false)&&metadata.at("embedding_dim")==dim&&
     metadata.at("hidden_shape")==json::array({5,dim}),"capture geometry/success");
   require(metadata.at("position")==entry.at("position"),"capture manifest position mismatch");
   const int recorded_seed=metadata.at("seed_token").get<int>();require(recorded_seed>=0&&recorded_seed<vocab,"capture seed bounds");
   int32_t noise_seed=-1;const auto noise_path=(directory/"noise_ids.i32").string();read(noise_path.c_str(),0,&noise_seed,4);
   require(noise_seed==recorded_seed,"capture seed/noise alignment");
   const std::string line=entry.at("verification_line").get<std::string>();std::smatch match;
   require(std::regex_search(line,match,std::regex(R"(draft=\[([^\]]+)\])")),"missing recorded proposal IDs");
   std::vector<int>observed;std::istringstream parser(match[1].str());int id;
   while(parser>>id){if(id<0)break;require(id<vocab,"observed proposal bounds");observed.push_back(id);}
   require(!observed.empty()&&observed.size()<=4,"empty/oversize observed chain");
   require(observed[0]==entry.at("native_proposal_top1").get<int>(),"manifest first proposal mismatch");
   std::smatch target_match;require(std::regex_search(line,target_match,std::regex(R"(tgt=\[([^\]]+)\])")),"missing target IDs");
   std::vector<int>target;std::istringstream target_parser(target_match[1].str());while(target_parser>>id)target.push_back(id);
   int matched_prefix=0;for(size_t i=0;i<observed.size()&&i<target.size();++i){if(observed[i]!=target[i])break;++matched_prefix;}
   ++case_count;observed_prefix_sum+=matched_prefix;
   std::vector<float>capture(5*dim);const auto hp=(directory/"hidden.f32").string();read(hp.c_str(),0,capture.data(),capture.size()*4);
   for(size_t depth=0;depth<observed.size();++depth) {
    seed=depth?observed[depth-1]:recorded_seed;
    std::copy_n(capture.data()+depth*dim,dim,hidden.data()+dim);
    std::vector<int32_t>gold;run(2,0,gold);
    ggml_backend_tensor_set(rq,capture.data()+depth*dim,0,dim*4);ggml_backend_tensor_set(rp,&seed,0,4);
    require(ggml_backend_graph_compute(backend,rg)==GGML_STATUS_SUCCESS,"rank logits compute");
    ggml_backend_tensor_get(rs,full_scores.data(),0,full_scores.size()*4);
    require(std::all_of(full_scores.begin(),full_scores.end(),[](float x){return std::isfinite(x);}),"nonfinite oracle logits");
    const int independent_gold=int(std::max_element(full_scores.begin(),full_scores.end())-full_scores.begin());
    require(independent_gold==gold[1],"production operation oracle disagreement");
    for(int mode=0;mode<2;++mode) {
     const int k=mode?4096:1024;std::vector<int32_t>ids;run(2,k,ids);
     const int proposal=ids[1];int rank=1;
     for(int token=0;token<vocab;++token)rank+=full_scores[token]>full_scores[proposal]||
       (full_scores[token]==full_scores[proposal]&&token<proposal);
     ++totals[mode][depth];hits[mode][depth]+=proposal==gold[1];
     if(!mode){++observed_count;reproduced+=proposal==observed[depth];}
     json result={{"case",case_name},{"position",metadata.at("position")},{"depth",depth},
      {"actual_recorded_previous",seed},{"actual_recorded_proposal",observed[depth]},
      {"candidates",k},{"full_production_top1",gold[1]},{"shortlist_top1",proposal},
      {"top1_match",proposal==gold[1]},{"shortlist_proposal_full_rank",rank},
      {"recorded_1024_reproduced",mode?json(nullptr):json(proposal==observed[depth])}};
     std::puts(result.dump().c_str());
    }
   }
   if(observed.size()==2&&matched_prefix==2&&target.size()>2&&target[2]>=0) {
    ++q4_eligible;seed=observed[1];std::copy_n(capture.data()+2*dim,dim,hidden.data()+dim);
    for(int mode=0;mode<2;++mode) {
     const int k=mode?4096:1024;std::vector<int32_t>candidate;run(2,k,candidate);
     const bool extra=candidate[1]==target[2];q4_extra[mode]+=extra;
     json q4={{"case",case_name},{"comparison","unobserved_q4_third_proposal_vs_observed_q3_target_bonus"},
      {"candidates",k},{"actual_recorded_previous",seed},{"third_proposal",candidate[1]},
      {"observed_exact_target_bonus",target[2]},{"extra_accepted_token",extra}};
     std::puts(q4.dump().c_str());
    }
   }
   // Keep a complete genuine block for one separate timing sample after all
   // recall cases. Never recursively substitute teacher-chain previous IDs.
   seed=recorded_seed;std::copy(capture.begin(),capture.end(),hidden.begin()+dim);
  }
  for(int mode=0;mode<2;++mode)for(int depth=0;depth<5;++depth)if(totals[mode][depth]) {
   json summary={{"summary","conditional_recall"},{"candidates",mode?4096:1024},
    {"depth",depth},{"matches",hits[mode][depth]},{"samples",totals[mode][depth]}};
   std::puts(summary.dump().c_str());
  }
  for(int mode=0;mode<2;++mode) {
   const double baseline=1.0+double(observed_prefix_sum)/case_count;
   const double extended=baseline+double(q4_extra[mode])/case_count;
   json q4summary={{"summary","q4_counterfactual_local_yield"},{"candidates",mode?4096:1024},
    {"cases",case_count},{"observed_q3_full_accept_cases",q4_eligible},
    {"extra_accepted_tokens",q4_extra[mode]},{"q3_mean_outputs_per_round",baseline},
    {"q4_mean_outputs_per_round",extended},{"q4_break_even_cost_ratio",extended/baseline},
    {"unobserved_proposals_only_not_full_model_run",true}};
   std::puts(q4summary.dump().c_str());
  }
  json reproduction={{"summary","recorded_1024_reproduction"},{"matches",reproduced},{"samples",observed_count}};std::puts(reproduction.dump().c_str());
  ggml_gallocr_free(ra);ggml_free(rc);
 } else {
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
   std::vector<int32_t>confidence_ids;run(q,k,confidence_ids,2);require(confidence_ids==ids,"shortlist confidence chain");
  }
  std::vector<int32_t>off_again;run(q,0,off_again);require(off_again==gold,"1024/4096/OFF cache toggle");
 }
 }
 if(!stream)for(int k:{0,1024,4096}){
  std::vector<int32_t>ids;run(3,k,ids);auto begin=std::chrono::steady_clock::now();const int n=20;for(int i=0;i<n;++i)run(3,k,ids);
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/n;
  std::printf("{\"q\":3,\"candidates\":%d,\"production_fused_component_wall_ms\":%.6f,\"repetitions\":%d}\n",k,ms,n);
 }
 dspark_release_thread_runtime_cache();ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_free(backend);return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
