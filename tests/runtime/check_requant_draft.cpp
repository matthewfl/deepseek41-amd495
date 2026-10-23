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
 const auto errors=ds41_requant::convert(root/"in.gguf",root/"out.gguf",3);assert(errors.size()==1&&errors[0].name=="dense");assert(errors[0].before==5*264&&errors[0].after==5*144);
 ggml_context *loaded=nullptr;gguf_init_params p{};p.ctx=&loaded;
 auto *out=gguf_init_from_file((root/"out.gguf").c_str(),p);assert(out&&loaded);
 assert(gguf_get_n_tensors(out)==3&&gguf_get_n_kv(out)==3);assert(gguf_get_val_u32(out,gguf_find_key(out,"test.identity"))==12345);assert(std::string(gguf_get_arr_str(out,gguf_find_key(out,"test.list"),1))=="second");
 assert(gguf_get_tensor_type(out,0)==GGML_TYPE_Q4_K);assert(gguf_get_tensor_type(out,1)==GGML_TYPE_MXFP4);assert(gguf_get_tensor_type(out,2)==GGML_TYPE_BF16);
 for(auto *t:{skip,head}){auto *copy=ggml_get_tensor(loaded,t->name);assert(copy&&ggml_nbytes(t)==ggml_nbytes(copy));assert(std::memcmp(t->data,copy->data,ggml_nbytes(t))==0);}
 std::vector<float> decoded(1280);dequantize_row_q4_K(static_cast<const block_q4_K*>(ggml_get_tensor(loaded,"dense")->data),decoded.data(),decoded.size());
 double err=0,energy=0;for(size_t i=0;i<decoded.size();++i){assert(std::isfinite(decoded[i]));double d=double(decoded[i])-independent[i];err+=d*d;energy+=double(independent[i])*independent[i];}
 assert(std::abs(err-errors[0].squared)<1e-12&&std::abs(energy-errors[0].energy)<1e-12);assert(err/energy<.02);
 bool refused=false;try{ds41_requant::convert(root/"in.gguf",root/"out.gguf",3);}catch(const std::exception&){refused=true;}assert(refused);
 // Already-requantized input must refuse rather than invent a second conversion.
 refused=false;try{ds41_requant::convert(root/"out.gguf",root/"again.gguf",1);}catch(const std::exception&){refused=true;}assert(refused&&!fs::exists(root/"again.gguf"));
 gguf_free(out);ggml_free(loaded);ggml_free(ctx);fs::remove_all(root);std::cout<<"dense requant structural/untouched/numerical fixture PASS\n";
}
