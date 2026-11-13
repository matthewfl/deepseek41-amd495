// Exercise the actual GPU observation helper and graph replay, without weights.
#include <hip/hip_runtime.h>
#include "ggml-cuda/ds41-sample-capture.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#define CK(x) do { auto e=(x);if(e!=hipSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,hipGetErrorString(e));abort();} } while(0)
template<class T>T *upload(const std::vector<T>&v){T*p;CK(hipMalloc(&p,v.size()*sizeof(T)));CK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));return p;}
static void run(int mode,int cadence) {
 constexpr int E=8,N=12,R=DS41_SAMPLE_ROUTES,D=DS41_SAMPLE_WIDTH;
 const size_t words=2*E+sizeof(ds41_sample_tail)/8, guard=8;
 std::vector<ds41_sample_row>rows(N);
 std::vector<float>x(N*D),weights(N*R);
 std::vector<int32_t>ids(N*R);std::vector<uint8_t>formats(E,16);formats[0]=4;
 for(int t=0;t<N;++t){
  rows[t]={uint64_t(100+t/3),uint64_t(65536+t),7,1,mode==0?0:mode==2?uint64_t(1+t%2):uint64_t(t%3)};
  if(mode==3&&t%4==0)rows[t].valid=0;
  for(int i=0;i<D;++i)x[t*D+i]=float((t*D+i)%127)*.01f;
  for(int r=0;r<R;++r){ids[t*R+r]=(t+r)%E;weights[t*R+r]=(t+r)%5?.25f:0.f;}
 }
 std::vector<uint64_t>initial(words),images(N*words+2*guard,0x5a5a5a5a5a5a5a5aULL);
 auto &tail=*reinterpret_cast<ds41_sample_tail*>(initial.data()+2*E);
 tail.magic=DS41_SAMPLE_MAGIC;tail.enabled=1;tail.counter=100;tail.cadence=cadence;tail.epoch=7;
 auto*journal=upload(initial);auto*output=upload(images);auto*controls=upload(rows);
 auto*input=upload(x);auto*route_ids=upload(ids);auto*routing=upload(weights);auto*codecs=upload(formats);
 hipStream_t stream;hipGraph_t graph;hipGraphExec_t exec;CK(hipStreamCreate(&stream));
 CK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
 ds41_capture_cohort_rows<12><<<1,256,0,stream>>>(reinterpret_cast<unsigned long long*>(journal),
  reinterpret_cast<ds41_sample_tail*>(journal+2*E),controls,input,route_ids,routing,codecs,D,R,E,N,output+guard,N,0);
 CK(hipStreamEndCapture(stream,&graph));CK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
 for(int replay=0;replay<2;++replay) {
  CK(hipMemcpy(journal,initial.data(),words*8,hipMemcpyHostToDevice));
  CK(hipGraphLaunch(exec,stream));CK(hipStreamSynchronize(stream));
  CK(hipMemcpy(images.data(),output,images.size()*8,hipMemcpyDeviceToHost));
  auto expected=initial;
  for(int t=0;t<N;++t) {
   const auto row=rows[t];
   if(row.valid==1&&row.serving_profile==0) {
    for(int r=0;r<R;++r)if(weights[t*R+r]!=0.f){auto id=ids[t*R+r];++expected[id];if(formats[id]==4)++expected[E+id];}
    auto &state=*reinterpret_cast<ds41_sample_tail*>(expected.data()+2*E);++state.counter;
    if(row.position%state.cadence==row.request_hash%state.cadence) {
     auto &record=state.records[state.records[0].sequence<=state.records[1].sequence?0:1];
     record.sequence=state.counter;record.request_hash=row.request_hash;record.position=row.position;record.precision_epoch=state.epoch;
     for(int r=0;r<R;++r){record.ids[r]=ids[t*R+r];record.routing[r]=weights[t*R+r];record.formats[r]=formats[ids[t*R+r]];}
     memcpy(record.values,x.data()+t*D,D*4);
    }
   }
   if(row.valid!=1) {
    // Padded controls are not cohort members: they change neither journal nor
    // their optional image slot. Real fast rows still publish unchanged images.
    for(size_t i=0;i<words;++i)assert(images[guard+t*words+i]==0x5a5a5a5a5a5a5a5aULL);
   } else assert(!memcmp(expected.data(),images.data()+guard+t*words,words*8));
  }
  for(size_t i=0;i<guard;++i)assert(images[i]==0x5a5a5a5a5a5a5a5aULL&&images[guard+N*words+i]==images[i]);
  std::vector<uint64_t>last(words);CK(hipMemcpy(last.data(),journal,words*8,hipMemcpyDeviceToHost));assert(last==expected);
  if(mode==2)assert(last==initial);
 }
 CK(hipGraphExecDestroy(exec));CK(hipGraphDestroy(graph));CK(hipStreamDestroy(stream));
 for(void*p:{(void*)journal,(void*)output,(void*)controls,(void*)input,(void*)route_ids,(void*)routing,(void*)codecs})CK(hipFree(p));
 printf("PASS GPU full/fast journal isolation mode=%d cadence=%d all-images=1 graph-replays=2 guarded=1\n",mode,cadence);
}
int main(){for(int mode=0;mode<4;++mode)for(int cadence:{1,3,32})run(mode,cadence);}
