#include "ggml.h"
#include "ggml-impl.h"
#include <hip/hip_fp16.h>
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-ds41-ffn-cohort.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <cmath>
extern "C" bool ds41_test_cohort_supported(const ggml_tensor*);
extern "C" void ds41_test_cohort_run(ggml_backend_t,ggml_tensor*);
extern "C" void *ds41_test_cohort_capture(ggml_backend_t,ggml_tensor*);
extern "C" void ds41_test_cohort_replay(ggml_backend_t,void*);
extern "C" void ds41_test_cohort_destroy(void*);
#define CK(x) do{assert((x)==hipSuccess);}while(0)
constexpr int D=5120,H=2304,E=384,R=6;
void run_case(int N){auto backend=ggml_backend_cuda_init(0);assert(backend);auto ctx=ggml_init({256*ggml_tensor_overhead()+ggml_graph_overhead(),nullptr,true});
 auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,N),ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,R,N),routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,R,N),shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,N);
 auto pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,E,6),formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,E);size_t words=2*E+sizeof(ds41_sample_tail)/8;
 auto journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,words),rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,N),image_owner=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,words,N+2);
 auto images=ggml_view_2d(ctx,image_owner,words,N,words*8,words*8);
 const size_t scratch_bytes=ggml_ds41_ffn_cohort_scratch_bytes(D,H,R,N);
 auto scratch_owner=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,(scratch_bytes+512)/4);
 auto scratch=ggml_view_1d(ctx,scratch_owner,scratch_bytes/4,256),output=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,D,N);
 output->op=GGML_OP_DS41_ADAPTIVE_FFN;output->src[0]=x;output->src[1]=ids;output->src[2]=routing;output->src[3]=pointers;output->src[4]=formats;output->src[5]=scratch;output->src[6]=shared;output->src[7]=journal;output->src[8]=rows;output->src[9]=images;
 int inter=H;float limit=10;memcpy(output->op_params,&inter,4);memcpy((char*)output->op_params+4,&limit,4);ggml_set_op_params_i32(output,GGML_DS41_FFN_COHORT_TAG_PARAM,GGML_DS41_FFN_COHORT_TAG);ggml_set_op_params_i32(output,GGML_DS41_FFN_COHORT_ROWS_PARAM,N);
 auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);assert(ds41_test_cohort_supported(output));
 std::vector<uint8_t>scratch_guard(256,0x5a),scratch_read(256);ggml_backend_tensor_set(scratch_owner,scratch_guard.data(),0,256);ggml_backend_tensor_set(scratch_owner,scratch_guard.data(),scratch_bytes+256,256);
 auto reject=[&](auto edit){ggml_tensor bad=*output;edit(bad);assert(!ds41_test_cohort_supported(&bad));};
 reject([](auto&b){ggml_set_op_params_i32(&b,GGML_DS41_FFN_COHORT_TAG_PARAM,0);});reject([](auto&b){ggml_set_op_params_i32(&b,GGML_DS41_FFN_COHORT_TAG_PARAM,123);});reject([&](auto&b){ggml_set_op_params_i32(&b,GGML_DS41_FFN_COHORT_ROWS_PARAM,N-1);});reject([](auto&b){ggml_set_op_params_i32(&b,2,1);});reject([](auto&b){b.src[9]=nullptr;});reject([](auto&b){b.src[8]=nullptr;});
 ggml_tensor short_scratch=*scratch;short_scratch.ne[0]=1;reject([&](auto&b){b.src[5]=&short_scratch;});ggml_tensor short_images=*images;short_images.ne[1]=N-1;reject([&](auto&b){b.src[9]=&short_images;});ggml_tensor no_tail=*journal;no_tail.ne[0]=2*E;reject([&](auto&b){b.src[7]=&no_tail;});
 std::mt19937 rng(495);std::vector<void*>owned;std::vector<uint64_t>ptr(6*E);std::vector<uint8_t>fmt(E,16);fmt[0]=fmt[12]=4;
 for(int e=0;e<24;++e)for(int p=0;p<(fmt[e]==4?6:3);++p){bool native=fmt[e]==4;size_t bytes=p>=3?size_t(D)*H/32:native?size_t(D)*H/2:size_t(D)*H/256*(p==2?84:66);std::vector<uint8_t>v(bytes);for(auto&z:v)z=rng();if(p>=3)std::fill(v.begin(),v.end(),121);else if(!native){auto scale=__float2half(.002f);int stride=p==2?84:66;for(size_t at=0;at<bytes;at+=stride){memcpy(v.data()+at+(p==2?80:0),&scale,2);if(p==2)memcpy(v.data()+at+82,&scale,2);}}void*g;CK(hipMalloc(&g,bytes));CK(hipMemcpy(g,v.data(),bytes,hipMemcpyHostToDevice));owned.push_back(g);ptr[p*E+e]=uint64_t(g);}
 std::vector<float>input(D*N),sh(D*N),weights(R*N);std::vector<int>selected(R*N);std::vector<ds41_sample_row>identity(N);
 for(auto&z:input)z=(int(rng()%2001)-1000)*.0005f;for(auto&z:sh)z=(int(rng()%2001)-1000)*.00001f;
 int widths[4]={2+(N>8),2+(N>9),2+(N>10),2+(N>11)};
 for(int t=0;t<N;++t){int stream=0,local=t;while(local>=widths[stream])local-=widths[stream++];identity[t]={uint64_t(100+stream),uint64_t(1000+stream*100+local),uint64_t(20+stream),1};for(int r=0;r<R;++r){selected[t*R+r]=stream*R+r;weights[t*R+r]=(t+r)%7?float(r+1)/30:0.f;}}
 ggml_backend_tensor_set(x,input.data(),0,input.size()*4);ggml_backend_tensor_set(shared,sh.data(),0,sh.size()*4);ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);ggml_backend_tensor_set(routing,weights.data(),0,weights.size()*4);ggml_backend_tensor_set(pointers,ptr.data(),0,ptr.size()*8);ggml_backend_tensor_set(formats,fmt.data(),0,E);ggml_backend_tensor_set(rows,identity.data(),0,identity.size()*sizeof(identity[0]));
 std::vector<uint64_t>initial(words,0);auto*tail=reinterpret_cast<ds41_sample_tail*>(initial.data()+2*E);tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->counter=13;tail->cadence=1;tail->epoch=77;tail->request_hash=999;tail->base_position=900;std::vector<uint64_t>guard(words*(N+2),0x5a5a5a5a5a5a5a5aULL);
 auto reset=[&](){ggml_backend_tensor_set(journal,initial.data(),0,words*8);ggml_backend_tensor_set(image_owner,guard.data(),0,guard.size()*8);};
 auto slice=[&](int t,int n,bool legacy){ggml_tensor op=*output;op.ne[1]=n;op.data=static_cast<char*>(output->data)+t*D*4;op.src[0]=ggml_view_2d(ctx,x,D,n,x->nb[1],t*D*4);op.src[1]=ggml_view_2d(ctx,ids,R,n,ids->nb[1],t*R*4);op.src[2]=ggml_view_2d(ctx,routing,R,n,routing->nb[1],t*R*4);op.src[6]=ggml_view_2d(ctx,shared,D,n,shared->nb[1],t*D*4);op.src[8]=ggml_view_2d(ctx,rows,GGML_DS41_SAMPLE_ROW_WORDS,n,rows->nb[1],t*sizeof(ds41_sample_row));ggml_set_op_params_i32(&op,2,t);if(legacy){op.src[7]=op.src[8]=op.src[9]=nullptr;ggml_set_op_params_i32(&op,2,0);ggml_set_op_params_i32(&op,GGML_DS41_FFN_COHORT_TAG_PARAM,0);}assert(ds41_test_cohort_supported(&op));ds41_test_cohort_run(backend,&op);};
 for(int cadence:{1,3}){tail->cadence=cadence;
 reset();ds41_test_cohort_run(backend,output);ggml_backend_synchronize(backend);std::vector<float>full(D*N),actual(D*N);std::vector<uint64_t>fullimages(words*N),readguard(guard.size());ggml_backend_tensor_get(output,full.data(),0,full.size()*4);for(float v:full)assert(std::isfinite(v));ggml_backend_tensor_get(images,fullimages.data(),0,fullimages.size()*8);ggml_backend_tensor_get(image_owner,readguard.data(),0,readguard.size()*8);for(size_t i=0;i<words;++i){assert(readguard[i]==guard[i]);assert(readguard[(N+1)*words+i]==guard[(N+1)*words+i]);}
 std::vector<uint64_t>expected=initial;for(int t=0;t<N;++t){for(int r=0;r<R;++r)if(weights[t*R+r]!=0){int e=selected[t*R+r];++expected[e];if(fmt[e]==4)++expected[E+e];}auto*st=reinterpret_cast<ds41_sample_tail*>(expected.data()+2*E);++st->counter;if(ds41_sample_row_due(identity[t],st->cadence)){int dest=st->records[0].sequence<=st->records[1].sequence?0:1;auto&rec=st->records[dest];rec.sequence=st->counter;rec.request_hash=identity[t].request_hash;rec.position=identity[t].position;rec.precision_epoch=77;for(int r=0;r<R;++r){rec.ids[r]=selected[t*R+r];rec.routing[r]=weights[t*R+r];rec.formats[r]=fmt[selected[t*R+r]];}memcpy(rec.values,input.data()+t*D,D*4);}assert(!memcmp(expected.data(),fullimages.data()+t*words,words*8));}
 reset();slice(0,5,false);slice(5,N-5,false);ggml_backend_synchronize(backend);std::vector<uint64_t>splitimages(fullimages.size());ggml_backend_tensor_get(images,splitimages.data(),0,splitimages.size()*8);ggml_backend_tensor_get(output,actual.data(),0,actual.size()*4);assert(!memcmp(full.data(),actual.data(),actual.size()*4));assert(!memcmp(fullimages.data(),splitimages.data(),splitimages.size()*8));
 for(int t=0;t<N;++t)slice(t,1,true);ggml_backend_synchronize(backend);ggml_backend_tensor_get(output,actual.data(),0,actual.size()*4);assert(!memcmp(full.data(),actual.data(),actual.size()*4));
 // Capture actual production operator, then replay twice after restoring journal.
 reset();void *captured=ds41_test_cohort_capture(backend,output);
 for(int replay=0;replay<2;++replay){reset();ds41_test_cohort_replay(backend,captured);ggml_backend_synchronize(backend);ggml_backend_tensor_get(output,actual.data(),0,actual.size()*4);ggml_backend_tensor_get(images,splitimages.data(),0,splitimages.size()*8);assert(!memcmp(full.data(),actual.data(),actual.size()*4));assert(!memcmp(fullimages.data(),splitimages.data(),splitimages.size()*8));}
 ds41_test_cohort_destroy(captured);
 // The original five-row/N-1 prefix-image contract remains admitted.
 reset();ggml_tensor legacy=*output;legacy.ne[1]=5;legacy.src[0]=ggml_view_2d(ctx,x,D,5,x->nb[1],0);legacy.src[1]=ggml_view_2d(ctx,ids,R,5,ids->nb[1],0);legacy.src[2]=ggml_view_2d(ctx,routing,R,5,routing->nb[1],0);legacy.src[6]=ggml_view_2d(ctx,shared,D,5,shared->nb[1],0);legacy.src[8]=ggml_view_2d(ctx,rows,GGML_DS41_SAMPLE_ROW_WORDS,5,rows->nb[1],0);legacy.src[9]=ggml_view_2d(ctx,images,words,4,images->nb[1],0);ggml_set_op_params_i32(&legacy,GGML_DS41_FFN_COHORT_TAG_PARAM,0);assert(ds41_test_cohort_supported(&legacy));ds41_test_cohort_run(backend,&legacy);ggml_backend_synchronize(backend);std::vector<uint64_t>legacyimages(words*4),last(words);ggml_backend_tensor_get(legacy.src[9],legacyimages.data(),0,legacyimages.size()*8);ggml_backend_tensor_get(journal,last.data(),0,words*8);assert(!memcmp(legacyimages.data(),fullimages.data(),legacyimages.size()*8));assert(!memcmp(last.data(),fullimages.data()+words*4,words*8));
 }
 auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,output);ggml_cuda_graph_pool_estimate pool;assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0),graph,&pool)&&pool.complete&&pool.total_charge==0);
 // Mask one route: grouped multiplicity changes, no fallback overlap or ABI change.
 auto masked=selected;masked[0]=-1;ggml_backend_tensor_set(ids,masked.data(),0,masked.size()*4);reset();ds41_test_cohort_run(backend,output);ggml_backend_synchronize(backend);std::vector<float>masked_full(D*N),masked_q1(D*N);ggml_backend_tensor_get(output,masked_full.data(),0,masked_full.size()*4);for(int t=0;t<N;++t)slice(t,1,true);ggml_backend_synchronize(backend);ggml_backend_tensor_get(output,masked_q1.data(),0,masked_q1.size()*4);assert(!memcmp(masked_full.data(),masked_q1.data(),masked_full.size()*4));
 const size_t numeric=ggml_ds41_ffn_cohort_scratch_bytes(D,H,R,N)-ggml_ds41_ffn_cohort_group_bytes(N);
 ggml_tensor old_scratch=*scratch;old_scratch.ne[0]=(numeric-1)/4;reject([&](auto&op){op.src[5]=&old_scratch;});
 ggml_tensor previous=*scratch;previous.ne[0]=numeric/4;auto buft=ggml_backend_cuda_buffer_type(0);const size_t alignment=ggml_backend_buft_get_alignment(buft);auto rounded=[&](size_t bytes){return (bytes+alignment-1)/alignment*alignment;};const size_t alloc_delta=rounded(ggml_backend_buft_get_alloc_size(buft,scratch))-rounded(ggml_backend_buft_get_alloc_size(buft,&previous));assert(alignment==128&&alloc_delta==1024);
 ggml_backend_tensor_get(scratch_owner,scratch_read.data(),0,256);assert(scratch_read==scratch_guard);ggml_backend_tensor_get(scratch_owner,scratch_read.data(),scratch_bytes+256,256);assert(scratch_read==scratch_guard);
 printf("PASS tagged q=%d actualoperator bitexactq1/split ALLN_journal_CPUoracle identities cadence1+3 capture_replay2 exact_guards malformed_and_oldscratch_rejected pool_complete_zero invalid_route_exact scratch=%zu aligned_alloc_delta=%zu\n",N,ggml_nbytes(scratch),alloc_delta);
 for(auto*p:owned)CK(hipFree(p));ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
}

int main(){for(int n=8;n<=12;++n)run_case(n);}
