#pragma once
// Diagnostic only: stream native MTP dense MXFP8 into standard Q4_K or Q8_0.
#include "ggml.h"
#include "gguf.h"
#include "../runtime/src/deepseek4/dspark_fp8_origin.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
namespace ds41_requant {
struct Error { std::string name; uint64_t before=0,after=0; double squared=0,energy=0,max_abs=0; };
inline void check(bool ok,const char *what) { if(!ok)throw std::runtime_error(what); }
inline std::vector<Error> convert(const std::filesystem::path &source,
 const std::filesystem::path &destination,unsigned threads,ggml_type destination_type=GGML_TYPE_Q4_K) {
 check(destination_type==GGML_TYPE_Q4_K||destination_type==GGML_TYPE_Q8_0,"destination type must be q4_k or q8_0");
 check(threads>=1&&threads<=32,"threads must be1..32");
 check(!std::filesystem::exists(destination),"destination already exists");
 ggml_context *raw=nullptr;gguf_init_params params{};params.no_alloc=true;params.ctx=&raw;
 std::unique_ptr<gguf_context,decltype(&gguf_free)> in(gguf_init_from_file(source.c_str(),params),gguf_free);
 std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(raw,ggml_free);
 check(bool(in)&&bool(tensors),"invalid source GGUF");
 std::unique_ptr<gguf_context,decltype(&gguf_free)> out(gguf_init_empty(),gguf_free);
 check(bool(out),"GGUF metadata allocation failed");gguf_set_kv(out.get(),in.get());
 check(gguf_find_key(in.get(),luce::common::dspark_fp8_origin_key)<0,"source already carries FP8 origin metadata");
 size_t selected=0;std::vector<std::string> origins;
 for(int64_t i=0;i<gguf_get_n_tensors(in.get());++i) {
  const char *name=gguf_get_tensor_name(in.get(),i);auto *t=ggml_get_tensor(tensors.get(),name);
  check(t,"missing tensor metadata");gguf_add_tensor(out.get(),t);
  if(t->type==GGML_TYPE_MXFP8) {
   check(t->ne[0]>1&&t->ne[1]>1&&t->ne[2]==1&&t->ne[3]==1,"refusing non-dense MXFP8 tensor");
   check(t->ne[0]%ggml_blck_size(destination_type)==0,"MXFP8 row is not a whole destination block");
   gguf_set_tensor_type(out.get(),name,destination_type);++selected;origins.emplace_back(name);
  }
 }
 check(selected!=0,"no native MXFP8 dense tensors");
 std::vector<const char*> origin_names;for(const auto &name:origins)origin_names.push_back(name.c_str());
 gguf_set_arr_str(out.get(),luce::common::dspark_fp8_origin_key,origin_names.data(),origin_names.size());
 ggml_quantize_init(destination_type);
 std::ifstream input(source,std::ios::binary);check(bool(input),"cannot open source");
 // A failed conversion leaves no misleading complete output.
 const auto temporary=std::filesystem::path(destination.string()+".partial");
 check(!std::filesystem::exists(temporary),"partial destination already exists");
 try {
  std::ofstream output(temporary,std::ios::binary|std::ios::trunc);check(bool(output),"cannot create output");
  std::vector<char> metadata(gguf_get_meta_size(out.get()));gguf_get_meta_data(out.get(),metadata.data());
  output.write(metadata.data(),metadata.size());
  std::vector<Error> errors;std::vector<char> copy(1<<20);
  for(int64_t i=0;i<gguf_get_n_tensors(in.get());++i) {
   auto *t=ggml_get_tensor(tensors.get(),gguf_get_tensor_name(in.get(),i));
   input.seekg(gguf_get_data_offset(in.get())+gguf_get_tensor_offset(in.get(),i));
   output.seekp(metadata.size()+gguf_get_tensor_offset(out.get(),i));
   if(t->type!=GGML_TYPE_MXFP8) {
    size_t left=gguf_get_tensor_size(in.get(),i);
    while(left) {const size_t n=std::min(left,copy.size());input.read(copy.data(),n);output.write(copy.data(),n);left-=n;}
   } else {
    Error error;error.name=t->name;error.before=gguf_get_tensor_size(in.get(),i);error.after=gguf_get_tensor_size(out.get(),i);
    const size_t cols=t->ne[0],rows=ggml_nelements(t)/cols;
    const size_t oldrow=ggml_row_size(GGML_TYPE_MXFP8,cols),newrow=ggml_row_size(destination_type,cols);
    constexpr size_t chunk_rows=64;
    std::vector<char> packed(oldrow*chunk_rows),quantized(newrow*chunk_rows);
    std::vector<float> decoded(cols*chunk_rows),restored(cols*chunk_rows);
    std::atomic<bool> valid{true};
    for(size_t row=0;row<rows;row+=chunk_rows) {
     const size_t count=std::min(chunk_rows,rows-row);input.read(packed.data(),count*oldrow);check(bool(input),"short source tensor");
     std::atomic<size_t> next{0};std::vector<std::thread> workers;
     const auto work=[&] {
      for(size_t r;(r=next.fetch_add(1))<count;) {
       float *x=decoded.data()+r*cols,*y=restored.data()+r*cols;
       ggml_get_type_traits(GGML_TYPE_MXFP8)->to_float(packed.data()+r*oldrow,x,cols);
       bool finite=true;for(size_t k=0;k<cols;++k)finite=finite&&std::isfinite(x[k]);
       if(!finite) {valid=false;continue;}
       const size_t n=ggml_quantize_chunk(destination_type,x,quantized.data()+r*newrow,0,1,cols,nullptr);
       if(n!=newrow) {valid=false;continue;}
       ggml_get_type_traits(destination_type)->to_float(quantized.data()+r*newrow,y,cols);
       for(size_t k=0;k<cols;++k)if(!std::isfinite(y[k]))valid=false;
      }
     };
     try {for(unsigned n=1;n<std::min<size_t>(threads,count);++n)workers.emplace_back(work);}
     catch(...) {for(auto &w:workers)w.join();throw;}
     work();for(auto &w:workers)w.join();check(valid.load(),"nonfinite source/result or quantizer size mismatch");
     for(size_t k=0;k<count*cols;++k) {const double x=decoded[k],d=double(restored[k])-x;error.energy+=x*x;error.squared+=d*d;error.max_abs=std::max(error.max_abs,std::abs(d));}
     output.write(quantized.data(),count*newrow);
    }
    errors.push_back(error);
   }
   check(bool(input)&&bool(output),"tensor IO failed");
  }
  // Include final tensor padding: readers and hashes see a complete aligned GGUF.
  const int64_t last=gguf_get_n_tensors(out.get())-1;
  const size_t end=metadata.size()+gguf_get_tensor_offset(out.get(),last)+gguf_get_tensor_size(out.get(),last);
  const size_t align=gguf_get_alignment(out.get()),padding=(align-end%align)%align;
  output.seekp(end);for(size_t n=0;n<padding;++n)output.put(0);
  output.close();check(bool(output),"output close failed");std::filesystem::rename(temporary,destination);return errors;
 } catch(...) {std::filesystem::remove(temporary);throw;}
}
}
