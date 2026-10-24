// Offline proposal approximation screen, never loads or changes target weights.
#include "deepseek4_dspark.h"
#include "common/dspark_head.h"
#include "replay_draft_manifest.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <regex>
#include <sstream>
#include <iostream>
#include <algorithm>
using namespace luce::common;using Json=nlohmann::json;using Clock=std::chrono::steady_clock;
static void need(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static std::vector<float> read(const std::filesystem::path&p,size_t n){need(std::filesystem::file_size(p)==n*4,"input size");std::vector<float>x(n);std::ifstream f(p,std::ios::binary);need(bool(f.read((char*)x.data(),n*4)),"input read");return x;}
static std::vector<int> ids(const std::string&s,const char*label){std::smatch m;need(std::regex_search(s,m,std::regex(std::string(label)+R"(=\[([^\]]+)\])")),"label parse");std::istringstream in(m[1].str());std::vector<int>v;int x;while(in>>x){if(x<0)break;v.push_back(x);}return v;}
int main(int argc,char**argv){try{
 need(argc==4 || (argc==6 && std::string(argv[4])=="--draft"),"usage: screen MANIFEST HEAD.bf16 OUTPUT_DIR [--draft MODEL.gguf]");auto input=ds41_replay::load(argv[1],argv[3]);need(input.cases.size()<=128,"bounded real cases");
 auto backend=ggml_backend_cuda_init(0);need(backend,"backend");DSparkDrafter d;auto artifact=input.cases[0].metadata.at("provenance").at("draft_model").get<std::string>();
 const auto captured_artifact=artifact;if(argc==6)artifact=argv[5];
 auto load=Clock::now();need(load_deepseek4_dspark_drafter(artifact,backend,d,nullptr,128),"draft load");need(d.block_size==5&&d.core.n_embd==5120,"draft geometry");d.flash_attention=true;
 auto ctx=ggml_init({2u<<20,nullptr,true});auto head=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,5120,129280);auto packed=ggml_ds41_vocab_pack(ctx,head);auto graph=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(graph,packed);auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);need(buffer,"head allocation");
 {std::ifstream f(argv[2],std::ios::binary);std::vector<char>x(ggml_nbytes(head));need(bool(f.read(x.data(),x.size())),"head read");ggml_backend_tensor_set(head,x.data(),0,x.size());}
 need(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"pack");ggml_backend_synchronize(backend);packed->op=GGML_OP_NONE;packed->src[0]=nullptr;
 DraftWeights dw{};dw.n_embd=5120;dw.dspark.enabled=true;dw.dspark.markov_rank=d.markov_rank;dw.dspark.vocab_size=d.vocab_size;dw.dspark.markov_w1=d.markov_w1;dw.dspark.markov_w2=d.markov_w2;
 std::cerr<<"load_s="<<std::chrono::duration<double>(Clock::now()-load).count()<<" one_draft_load=1 target_loads=0\n";
 Json results=Json::array();int case_no=0;
 for(const auto &item:input.cases){auto features=read(item.capture/"features.f32",128*3*5120);const int saved_block=item.metadata.at("block_size");auto noise=read(item.capture/"noise.f32",saved_block*5120);need(saved_block>=2 && saved_block<=5,"saved block");if(saved_block<5){noise.resize(5*5120);for(int row=saved_block;row<5;++row)std::copy_n(noise.data()+5120,5120,noise.data()+row*5120);}int seed=item.metadata.at("seed_token"),position=item.metadata.at("position");auto observed=item.entry.contains("recorded")?item.entry.at("recorded").get<std::vector<int>>():ids(item.entry.at("verification_line"),"draft");auto target=item.entry.contains("target_known")?item.entry.at("target_known").get<std::vector<int>>():ids(item.entry.at("verification_line"),"tgt");need(observed.size()==2&&target.size()>=1,"q3 labels");
  for(int order=0;order<(std::getenv("DS41_MTP_SCREEN_ONLY_BLOCK2")?1:3);++order){const bool screen2=std::getenv("DS41_MTP_SCREEN_BLOCK2") && std::string(std::getenv("DS41_MTP_SCREEN_BLOCK2"))=="1";const int blocks[]{screen2?2:3,screen2?3:4,5};int block=std::getenv("DS41_MTP_SCREEN_ONLY_BLOCK2")?2:blocks[(case_no+order)%3];reset_deepseek4_dspark_runtime_cache();dspark_release_thread_runtime_cache();std::vector<float>hidden,confidence,padded(3*5120,0);std::vector<int32_t>proposal;
   auto forward=[&]{need(deepseek4_dspark_draft_forward(backend,d,noise.data(),features.data(),128,position,hidden,&confidence,block),"forward");need(d.block_size==5,"immutable checkpoint block");};
   auto project=[&]{need(hidden.size()==size_t(block*5120),"output shape");std::copy_n(hidden.data(),2*5120,padded.data()+5120);need(dspark_markov_correct_greedy_chain_fused(dw,backend,head,padded.data(),3,seed,proposal,nullptr,nullptr,nullptr,packed,1024),"head");need(proposal.size()==3&&proposal[0]==seed,"head output");};
   forward();project();const bool baseline_match=proposal[1]==observed[0]&&proposal[2]==observed[1];
   if(block==saved_block&&!baseline_match){auto mismatch=std::filesystem::path(argv[3])/"mismatches"/item.name;std::filesystem::create_directories(mismatch);for(const auto &v:std::vector<std::pair<std::string,const std::vector<float>*>>{{"hidden",&hidden},{"confidence_hidden",&confidence}}){std::ofstream f(mismatch/(v.first+".f32"),std::ios::binary);f.write((const char*)v.second->data(),v.second->size()*sizeof(float));need(bool(f),"mismatch write");}std::cerr<<"baseline_mismatch case="<<item.name<<" actual="<<Json(proposal)<<" recorded="<<Json(observed)<<'\n';}
   std::vector<int32_t>gold=proposal;std::vector<double>core,full;
   for(int repeat=0;repeat<3;++repeat){auto start=Clock::now();forward();auto middle=Clock::now();project();auto end=Clock::now();ggml_backend_synchronize(backend);need(proposal==gold,"repeat deterministic");core.push_back(std::chrono::duration<double,std::milli>(middle-start).count());full.push_back(std::chrono::duration<double,std::milli>(end-start).count());}
   std::sort(core.begin(),core.end());std::sort(full.begin(),full.end());int lower=0,upper=0;bool unknown=false;
   if(proposal[1]==target[0]){lower=1;upper=1;if(proposal[1]==observed[0]&&target.size()>=2){if(proposal[2]==target[1])lower=upper=2;}else{upper=2;unknown=true;}}
   Json row={{"draft_artifact",artifact},{"captured_draft_artifact",captured_artifact},{"alternate_draft",artifact!=captured_artifact},{"case",item.name},{"phase",item.entry.value("phase",std::string("legacy"))},{"labels_censored",item.entry.value("labels_censored",false)},{"block",block},{"position",position},{"proposal",proposal},{"recorded",observed},{"matches_recorded_proposals",baseline_match},{"target_old_branch",target},{"prefix_lower",lower},{"prefix_upper",upper},{"second_label_unknown",unknown},{"core_ms",core[1]},{"forward_plus_q3_head_ms",full[1]}};results.push_back(row);std::cout<<row.dump()<<std::endl;
  }++case_no;
 }
 std::filesystem::create_directories(argv[3]);std::ofstream out(std::filesystem::path(argv[3])/"results.json");out<<results.dump(2)<<'\n';out.close();
 reset_deepseek4_dspark_runtime_cache();dspark_release_thread_runtime_cache();ggml_backend_buffer_free(buffer);ggml_free(ctx);deepseek4_release_runtime_graphs(d.core);free_deepseek4_dspark_drafter(d);ggml_backend_free(backend);
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;} }
