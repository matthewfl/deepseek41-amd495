// Compile actual modified HIP TU into this model-free executable. Shared-library
// dispatch interposition is checked with the split launch counter.
#include "ggml-cuda/fattn.cu"
#define main existing_attention_fixture_main
#include "check_paged_attention_batch.cpp"
#undef main

std::pair<double,double> errors(const std::vector<float>&a,const std::vector<float>&b){
 assert(a.size()==b.size());double e=0,n=0,m=0;for(size_t i=0;i<a.size();i++){assert(std::isfinite(a[i])&&std::isfinite(b[i]));double d=double(a[i])-b[i];e+=d*d;n+=double(b[i])*b[i];m=std::max(m,std::abs(d));}return{e/std::max(n,1e-30),m};
}
template<class T>std::vector<T> read_tensor(ggml_tensor*t){std::vector<T>v(ggml_nbytes(t)/sizeof(T));ggml_backend_tensor_get(t,v.data(),0,ggml_nbytes(t));return v;}
// Independent scalar reference: F16 Q/K boundary, double dot/softmax/PV.
// Sample eight heads per token; all640 visible key rows participate.
std::vector<float> oracle(Inputs &in){
 auto q=read_tensor<float>(in.query);auto raw=read_tensor<ggml_fp16_t>(in.raw_bank);auto comp=read_tensor<ggml_fp16_t>(in.compressed);auto ids=read_tensor<int>(in.selected);auto sinks=read_tensor<float>(in.sinks);
 std::vector<float>out(size_t(in.q)*heads*dim,0);
 for(int t=0;t<in.q;t++)for(int h=0;h<heads;h+=8){std::vector<const ggml_fp16_t*>rows;for(int r=t;r<t+window;r++)rows.push_back(raw.data()+size_t(r)*dim);for(int k=0;k<keep;k++){int r=ids[t*keep+k];if(r>=0&&r<(in.position+t+1)/in.ratio)rows.push_back(comp.data()+size_t(in.physical_map[r])*dim);}
 std::vector<double>score(rows.size());double max=sinks[h];for(size_t r=0;r<rows.size();r++){double dot=0;for(int d=0;d<dim;d++)dot+=double(ggml_fp16_to_fp32(ggml_fp32_to_fp16(q[(size_t(h)*in.q+t)*dim+d])))*ggml_fp16_to_fp32(rows[r][d]);score[r]=dot/std::sqrt(double(dim));max=std::max(max,score[r]);}double sum=std::exp(double(sinks[h])-max);for(auto &v:score){v=std::exp(v-max);sum+=v;}for(int d=0;d<dim;d++){double v=0;for(size_t r=0;r<rows.size();r++)v+=score[r]*ggml_fp16_to_fp32(rows[r][d]);out[(size_t(t)*heads+h)*dim+d]=float(v/sum);}}
 return out;
}
std::pair<double,double> oracle_errors(const std::vector<float>&a,const std::vector<float>&b,int q){std::vector<float>x,y;for(int t=0;t<q;t++)for(int h=0;h<heads;h+=8)for(int d=0;d<dim;d++){x.push_back(a[(size_t(t)*heads+h)*dim+d]);y.push_back(b[(size_t(t)*heads+h)*dim+d]);}return errors(x,y);}
void tiny_splits(){
 for(int count:{0,1,16,17,31})for(int sink_mode:{0,1,2}){
  const int physical=32;std::vector<float>q(heads*dim),raw(physical*dim,NAN),sink(heads,sink_mode==2?1000.f:.3f),base(heads*dim),out(base.size());std::vector<half>mask(physical,__float2half(0));
  for(size_t i=0;i<q.size();i++)q[i]=random_value(i,3);for(int i=0;i<count*dim;i++)raw[i]=random_value(i,7);
  int bounds[4]={0,count-1,0,-1},zero=0;float*dq,*dr,*ds,*db,*do_,*partial;half*dm;int*dv,*di,*dc;
#define ALLOC(P,N) checked(hipMalloc(&(P),(N)))
  ALLOC(dq,q.size()*4);ALLOC(dr,raw.size()*4);ALLOC(ds,sink.size()*4);ALLOC(db,base.size()*4);ALLOC(do_,out.size()*4);ALLOC(partial,heads*5*514*4);ALLOC(dm,physical*2);ALLOC(dv,16);ALLOC(di,4);ALLOC(dc,4);
#undef ALLOC
  checked(hipMemcpy(dq,q.data(),q.size()*4,hipMemcpyHostToDevice));checked(hipMemcpy(dr,raw.data(),raw.size()*4,hipMemcpyHostToDevice));checked(hipMemcpy(ds,sink.data(),sink.size()*4,hipMemcpyHostToDevice));checked(hipMemcpy(dm,mask.data(),physical*2,hipMemcpyHostToDevice));checked(hipMemcpy(dv,bounds,16,hipMemcpyHostToDevice));checked(hipMemcpy(di,&zero,4,hipMemcpyHostToDevice));checked(hipMemcpy(dc,&zero,4,hipMemcpyHostToDevice));
  ds4_inverse_rope_params rope{};const auto run=[&](auto tag){constexpr int parts=decltype(tag)::value;ds4_flash_attn_d512_streaming_wmma_kernel<1,false,true,16,parts><<<dim3(1,heads/16,parts),dim3(32,16)>>>(parts==1?db:partial,dq,heads*dim,dim,nullptr,dm,sink_mode?ds:nullptr,1,heads,physical,1.f/std::sqrt(float(dim)),dv,di,dc,1,rope,nullptr,nullptr,dr,nullptr,di,physical);if constexpr(parts>1)ds4_flash_attn_d512_indexed_split_stage2_kernel<parts><<<dim3(1,heads),256>>>(do_,partial,1,heads,rope,nullptr);checked(hipDeviceSynchronize());};
  run(std::integral_constant<int,1>{});checked(hipMemcpy(base.data(),db,base.size()*4,hipMemcpyDeviceToHost));
  const auto test=[&](auto tag){run(tag);checked(hipMemcpy(out.data(),do_,out.size()*4,hipMemcpyDeviceToHost));auto e=errors(out,base);assert(e.first<1e-4);printf("tiny rows=%d sink=%d parts=%d nmse=%.9g maxabs=%.9g finite=1\n",count,sink_mode,decltype(tag)::value,e.first,e.second);};test(std::integral_constant<int,4>{});test(std::integral_constant<int,5>{});
  for(void*p:{(void*)dq,(void*)dr,(void*)ds,(void*)db,(void*)do_,(void*)partial,(void*)dm,(void*)dv,(void*)di,(void*)dc})checked(hipFree(p));
 }
}
int main(){
 setvbuf(stdout,nullptr,_IONBF,0);setenv("GGML_CUDA_MLA_STREAM_TOPK","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES","16",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);
 for(int q:{1,2,3,5})for(int ratio:{1,2})for(int overlap:{0,100})for(int scenario:{0,1,2,3}){
  Inputs in(backend,q,65536,ratio,overlap,unsigned(scenario),scenario==1?512.f:1.f);if(scenario==2)write(in.sinks,std::vector<float>(heads,1000.f));
  Pipeline graph(backend,in,true,false,scenario==3);setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS","1",1);auto reference=graph.compute(backend);auto truth=scenario==3?reference:oracle(in);auto base_error=oracle_errors(reference,truth,q);
  for(int parts:{1,4,5}){setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS",std::to_string(parts).c_str(),1);auto before=g_ds4_stream_wmma_split_launches;auto actual=graph.compute(backend);assert(g_ds4_stream_wmma_split_launches==before+(parts>1));auto delta=errors(actual,reference);auto quality=oracle_errors(actual,truth,q);assert(delta.first<1e-4);assert(quality.first<=std::max(1e-6,base_error.first*4));
   std::vector<ggml_fp16_t>poison(dim,ggml_fp32_to_fp16(NAN));for(int r=in.logical-2;r<in.logical;r++)ggml_backend_tensor_set(in.compressed,poison.data(),size_t(in.physical_map[r])*dim*2,dim*2);auto future=graph.compute(backend);assert(errors(future,actual).second==0);
   std::vector<float>raw_future(dim,NAN);ggml_backend_tensor_set(in.current,raw_future.data(),size_t(q-1)*dim*4,dim*4);future=graph.compute(backend);assert(std::equal(actual.begin(),actual.begin()+size_t(q-1)*heads*dim,future.begin()));write(in.current,in.current_values);
   for(int repeat=0;repeat<3;repeat++){auto timing=graph.scheduling_time(backend,10);printf("split q=%d ratio=%d overlap=%d scenario=%d parts=%d sample=%d delta_nmse=%.9g delta_maxabs=%.9g oracle_nmse=%.9g oracle_maxabs=%.9g baseline_oracle_nmse=%.9g event_ms=%.6f wall_ms=%.6f future_exact=1\n",q,ratio,overlap,scenario,parts,repeat,delta.first,delta.second,quality.first,quality.second,base_error.first,timing.event_ms,timing.wall_ms);}
  }
 }
 tiny_splits();
 ggml_backend_free(backend);puts("PASS split4/5 numeric/future/dispatch screen; no full-model quality claim");
}
