#include "../../tools/requant_draft.h"
#include "ggml-quants.h"
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
int main() {
 namespace fs=std::filesystem;
 const auto root=fs::temp_directory_path()/("requant-draft-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));fs::create_directories(root);
 auto *ctx=ggml_init({1<<20,nullptr,false});assert(ctx);
 auto *dense=ggml_new_tensor_2d(ctx,GGML_TYPE_MXFP8,256,5);ggml_set_name(dense,"dense");
 auto *skip=ggml_new_tensor_2d(ctx,GGML_TYPE_MXFP4,256,2);ggml_set_name(skip,"expert");
 auto *head=ggml_new_tensor_1d(ctx,GGML_TYPE_BF16,256);ggml_set_name(head,"norm");
 std::memset(skip->data,37,ggml_nbytes(skip));std::memset(head->data,91,ggml_nbytes(head));
 auto *blocks=static_cast<block_mxfp8*>(dense->data);
 std::vector<float> independent(1280);
 for(int r=0;r<5;++r){for(int s=0;s<8;++s)blocks[r].e[s]=120+s%3;for(int k=0;k<256;++k){const unsigned code=(k*13+r*7)%120;blocks[r].qs[k]=code;const int e=(code&127)>>3,m=code&7;const double value=e?std::ldexp(1.+m/8.,e-7):std::ldexp(double(m),-9);independent[r*256+k]=std::ldexp(value,int(blocks[r].e[k/32])-127);}}
 auto *g=gguf_init_empty();gguf_set_val_str(g,"general.architecture","fixture");gguf_set_val_u32(g,"test.identity",12345);const char *names[]={"first","second"};gguf_set_arr_str(g,"test.list",names,2);
 for(auto *t:{dense,skip,head})gguf_add_tensor(g,t);
 assert(gguf_write_to_file(g,(root/"in.gguf").c_str(),false));gguf_free(g);
 for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q8_0}) {
 const auto output=root/(type==GGML_TYPE_Q4_K?"q4.gguf":"q8.gguf");
 const auto errors=type==GGML_TYPE_Q4_K?ds41_requant::convert(root/"in.gguf",output,3):ds41_requant::convert(root/"in.gguf",output,3,type);assert(errors.size()==1&&errors[0].name=="dense");assert(errors[0].before==5*264&&errors[0].after==5*ggml_row_size(type,256));
 ggml_context *loaded=nullptr;gguf_init_params p{};p.ctx=&loaded;
 auto *out=gguf_init_from_file((output).c_str(),p);assert(out&&loaded);
 assert(gguf_get_n_tensors(out)==3&&gguf_get_n_kv(out)==4);assert(std::string(gguf_get_val_str(out,gguf_find_key(out,"general.architecture")))=="fixture");assert(gguf_get_val_u32(out,gguf_find_key(out,"test.identity"))==12345);assert(std::string(gguf_get_arr_str(out,gguf_find_key(out,"test.list"),1))=="second");
 const auto origins=luce::common::load_dspark_fp8_origins(out,loaded);
 assert(origins.size()==errors.size()&&origins.count("dense")==1);
 const auto origin_id=gguf_find_key(out,luce::common::dspark_fp8_origin_key);
 assert(gguf_get_kv_type(out,origin_id)==GGUF_TYPE_ARRAY&&gguf_get_arr_type(out,origin_id)==GGUF_TYPE_STRING);
 assert(gguf_get_arr_n(out,origin_id)==1&&std::string(gguf_get_arr_str(out,origin_id,0))==errors[0].name);
 assert(luce::common::dspark_requires_fp8_input(origins,ggml_get_tensor(loaded,"dense")));
 auto *slice=ggml_view_2d(ctx,ggml_get_tensor(loaded,"dense"),256,1,ggml_get_tensor(loaded,"dense")->nb[1],0);
 assert(luce::common::dspark_requires_fp8_input(origins,slice));
 assert(!luce::common::dspark_requires_fp8_input({},ggml_get_tensor(loaded,"dense")));
 assert(luce::common::dspark_requires_fp8_input({},dense)&&luce::common::dspark_requires_fp8_input({},skip));
 assert(!luce::common::dspark_requires_fp8_input(origins,head));
 assert(gguf_get_tensor_type(out,0)==type);assert(gguf_get_tensor_type(out,1)==GGML_TYPE_MXFP4);assert(gguf_get_tensor_type(out,2)==GGML_TYPE_BF16);
 for(auto *t:{skip,head}){auto *copy=ggml_get_tensor(loaded,t->name);assert(copy&&ggml_nbytes(t)==ggml_nbytes(copy));assert(std::memcmp(t->data,copy->data,ggml_nbytes(t))==0);}
 std::vector<float> decoded(1280);if(type==GGML_TYPE_Q4_K)dequantize_row_q4_K(static_cast<const block_q4_K*>(ggml_get_tensor(loaded,"dense")->data),decoded.data(),decoded.size());
 else dequantize_row_q8_0(static_cast<const block_q8_0*>(ggml_get_tensor(loaded,"dense")->data),decoded.data(),decoded.size());
 double err=0,energy=0;for(size_t i=0;i<decoded.size();++i){assert(std::isfinite(decoded[i]));double d=double(decoded[i])-independent[i];err+=d*d;energy+=double(independent[i])*independent[i];}
 assert(std::abs(err-errors[0].squared)<1e-12&&std::abs(energy-errors[0].energy)<1e-12);assert(err/energy<(type==GGML_TYPE_Q4_K?.02:.0001));
 std::cout<<ggml_type_name(type)<<" independent dequant NMSE="<<err/energy<<"\n";
 bool refused=false;try{ds41_requant::convert(root/"in.gguf",output,3);}catch(const std::exception&){refused=true;}assert(refused);
 // Already-requantized input must refuse rather than invent a second conversion.
 refused=false;try{ds41_requant::convert(output,root/"again.gguf",1);}catch(const std::exception&){refused=true;}assert(refused&&!fs::exists(root/"again.gguf"));
 // The same strict parser used by both descriptor and runtime loaders rejects
 // malformed provenance before allocating/loading tensor payloads.
 auto rejected=[&]{bool no=false;try{(void)luce::common::load_dspark_fp8_origins(out,loaded);}catch(const std::invalid_argument&){no=true;}assert(no);};
 const char *duplicate[]={"dense","dense"};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,duplicate,2);rejected();
 const char *missing[]={"missing"};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,missing,1);rejected();
 const char *wrong[]={"norm"};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,wrong,1);rejected();
 auto *matrix=ggml_get_tensor(loaded,"dense");const auto saved_type=matrix->type;matrix->type=GGML_TYPE_MXFP8;
 const char *one[]={"dense"};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,one,1);rejected();matrix->type=saved_type;
 matrix->ne[2]=2;rejected();matrix->ne[2]=1;
 gguf_set_val_str(out,luce::common::dspark_fp8_origin_key,"dense");rejected();
 const uint32_t numeric[]={1};gguf_set_arr_data(out,luce::common::dspark_fp8_origin_key,GGUF_TYPE_UINT32,numeric,1);rejected();
 // Selectively marked shared gate/up may not silently disagree while the
 // graph reuses a single activation preparation for both projections.
 auto *pair_ctx=ggml_init({1<<16,nullptr,true});assert(pair_ctx);
 auto *gate=ggml_new_tensor_2d(pair_ctx,GGML_TYPE_Q8_0,256,2),*up=ggml_new_tensor_2d(pair_ctx,GGML_TYPE_Q8_0,256,2);
 ggml_set_name(gate,"blk.0.ffn_gate_shexp.weight");ggml_set_name(up,"blk.0.ffn_up_shexp.weight");
 const char *gate_only[]={gate->name};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,gate_only,1);
 bool disagreement=false;try{(void)luce::common::load_dspark_fp8_origins(out,pair_ctx);}catch(const std::invalid_argument&){disagreement=true;}assert(disagreement);
 const char *both[]={gate->name,up->name};gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,both,2);
 assert(luce::common::load_dspark_fp8_origins(out,pair_ctx).size()==2);
 up->type=GGML_TYPE_MXFP8;gguf_set_arr_str(out,luce::common::dspark_fp8_origin_key,gate_only,1);
 assert(luce::common::load_dspark_fp8_origins(out,pair_ctx).size()==1);ggml_free(pair_ctx);
 gguf_free(out);ggml_free(loaded);
 }
 bool refused=false;try{ds41_requant::convert(root/"in.gguf",root/"bad-type.gguf",1,GGML_TYPE_F32);}catch(const std::exception&){refused=true;}assert(refused&&!fs::exists(root/"bad-type.gguf"));
 blocks[0].qs[0]=1;blocks[0].e[0]=247; // Invalid scale decodes to infinity; never publish an artifact.
 auto *bad=gguf_init_empty();gguf_add_tensor(bad,dense);assert(gguf_write_to_file(bad,(root/"nan.gguf").c_str(),false));gguf_free(bad);
 for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q8_0}) {
  auto output=root/(type==GGML_TYPE_Q4_K?"nan-q4.gguf":"nan-q8.gguf");refused=false;
  try{ds41_requant::convert(root/"nan.gguf",output,2,type);}catch(const std::exception&){refused=true;}
  assert(refused&&!fs::exists(output)&&!fs::exists(output.string()+".partial"));
 }
 ggml_free(ctx);fs::remove_all(root);std::cout<<"dense requant structural/untouched/numerical fixture PASS\n";
}
