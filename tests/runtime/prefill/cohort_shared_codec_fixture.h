// Explicit synthetic codec variant. The original Q8 case remains unchanged.
struct CohortSharedCodecFixture {
 DeepSeek4Weights &weights;ggml_backend_t backend;
 ggml_context *context=nullptr;ggml_backend_buffer_t buffer=nullptr;
 std::array<ggml_tensor*,3> original{};
 CohortSharedCodecFixture(DeepSeek4Weights&w,ggml_backend_t b):weights(w),backend(b){
  if(!std::getenv("DS41_COHORT_SHARED_MXFP8"))return;
  original={w.layers[0].ffn_gate_shexp,w.layers[0].ffn_up_shexp,w.layers[0].ffn_down_shexp};
  for(const auto &layer:w.layers)need(layer.ffn_gate_shexp==original[0]&&layer.ffn_up_shexp==original[1]&&layer.ffn_down_shexp==original[2],"fixture shared immutable weight aliases");
  try {
   context=ggml_init({16*ggml_tensor_overhead()+4096,nullptr,true});need(context,"MXFP8 fixture metadata");
   std::array<ggml_tensor*,3> matrices;
   for(int p=0;p<3;++p)matrices[p]=ggml_new_tensor_2d(context,GGML_TYPE_MXFP8,original[p]->ne[0],original[p]->ne[1]);
   buffer=ggml_backend_alloc_ctx_tensors(context,backend);need(buffer,"MXFP8 fixture allocation");
   for(int p=0;p<3;++p){
    auto *source=original[p];auto *target=matrices[p];
    std::vector<uint8_t> encoded(ggml_nbytes(source)),converted(ggml_nbytes(target));
    std::vector<float> values(ggml_nelements(source)),roundtrip(values.size());
    ggml_backend_tensor_get(source,encoded.data(),0,encoded.size());
    const auto decode=ggml_get_type_traits(source->type)->to_float;need(decode,"source shared codec decoder");
    decode(encoded.data(),values.data(),values.size());
    const size_t bytes=ggml_quantize_chunk(GGML_TYPE_MXFP8,values.data(),converted.data(),0,target->ne[1],target->ne[0],nullptr);
    need(bytes==converted.size()&&ggml_validate_row_data(GGML_TYPE_MXFP8,converted.data(),converted.size()),"valid canonical MXFP8 conversion");
    ggml_get_type_traits(GGML_TYPE_MXFP8)->to_float(converted.data(),roundtrip.data(),roundtrip.size());
    double error=0,energy=0;for(size_t i=0;i<values.size();++i){need(std::isfinite(roundtrip[i]),"finite MXFP8 fixture weight");error+=std::pow(double(values[i])-roundtrip[i],2);energy+=double(values[i])*values[i];}
    printf("SHARED_CODEC projection%d source=%s target=MXFP8 bytes%zu conversion_nmse%.12g\n",p,ggml_type_name(source->type),bytes,error/std::max(energy,1e-30));
    ggml_backend_tensor_set(target,converted.data(),0,converted.size());
   }
   for(auto &layer:w.layers){layer.ffn_gate_shexp=matrices[0];layer.ffn_up_shexp=matrices[1];layer.ffn_down_shexp=matrices[2];}
  }catch(...){reset();throw;}
 }
 void reset(){
  if(!context)return;
  ggml_backend_synchronize(backend);deepseek4_release_runtime_graphs(weights);
  for(auto &layer:weights.layers){layer.ffn_gate_shexp=original[0];layer.ffn_up_shexp=original[1];layer.ffn_down_shexp=original[2];}
  if(buffer)ggml_backend_buffer_free(buffer);buffer=nullptr;ggml_free(context);context=nullptr;
 }
 ~CohortSharedCodecFixture(){reset();}
};
