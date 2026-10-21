#include <hip/hip_runtime.h>
#include "deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-capture.cuh"
#include <cassert>
#include <cstdio>
#include <vector>
#define H(call) do{auto error=(call);if(error!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(error));return 1;}}while(0)
__global__ void capture(ds41_sample_tail *tail,const float *x,const int32_t *ids,const float *routing,const uint8_t *formats) {
 ds41_capture_sample(tail,x,ids,routing,formats,5120,6,384);
}
int main(){
 ds41_sample_tail *device=nullptr,host{};float *x=nullptr,*routing=nullptr;int32_t *ids=nullptr;uint8_t *formats=nullptr;
 H(hipMalloc(&device,sizeof(host)));H(hipMalloc(&x,5120*4));H(hipMalloc(&routing,6*4));H(hipMalloc(&ids,6*4));H(hipMalloc(&formats,384));
 std::vector<float> input(5120);for(int i=0;i<5120;++i)input[i]=(i%73-36)*.125f;
 int32_t selected[6]={3,3,7,383,-1,10};float weights[6]={.2f,.3f,0,.1f,0,.4f};std::vector<uint8_t> codecs(384,16);codecs[383]=4;
 H(hipMemcpy(x,input.data(),5120*4,hipMemcpyHostToDevice));H(hipMemcpy(ids,selected,6*4,hipMemcpyHostToDevice));H(hipMemcpy(routing,weights,6*4,hipMemcpyHostToDevice));H(hipMemcpy(formats,codecs.data(),384,hipMemcpyHostToDevice));
 host.magic=DS41_SAMPLE_MAGIC;host.enabled=1;host.cadence=2;host.request_hash=991;host.base_position=65536;host.epoch=17;
 H(hipMemcpy(device,&host,sizeof(host),hipMemcpyHostToDevice));
 hipStream_t stream;H(hipStreamCreate(&stream));hipGraph_t graph;hipGraphExec_t exec;
 H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));capture<<<20,256,0,stream>>>(device,x,ids,routing,formats);H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
 for(int i=0;i<5;++i)H(hipGraphLaunch(exec,stream));H(hipStreamSynchronize(stream));H(hipMemcpy(&host,device,sizeof(host),hipMemcpyDeviceToHost));assert(host.counter==5);
 for(auto &record:host.records){assert(record.sequence==3||record.sequence==5);assert(record.position==65536+record.sequence-1);assert(record.precision_epoch==17&&record.request_hash==991);for(int i=0;i<5120;++i)assert(record.values[i]==input[i]);for(int j=0;j<6;++j){assert(record.ids[j]==selected[j]&&record.routing[j]==weights[j]);assert(record.formats[j]==(selected[j]<0?0:codecs[selected[j]]));}}
 H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));H(hipStreamDestroy(stream));H(hipFree(device));H(hipFree(x));H(hipFree(ids));H(hipFree(routing));H(hipFree(formats));std::puts("sample capture graph replay PASS");
}
