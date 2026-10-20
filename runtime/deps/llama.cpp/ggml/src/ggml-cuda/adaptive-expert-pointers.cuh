#pragma once
// Host registry for canonical type107 expert payloads. Immutable table addresses
// survive q=1 graph reuse; only owner-stream publication may update contents.
#include <map>
#include <mutex>
#include <vector>
namespace ds41_adaptive {
struct Entry { void ** pointers=nullptr; int count=0,device=0; uint64_t epoch=0; };
inline std::mutex mutex;
inline std::map<const void *,Entry> entries;
inline const void * const * lookup(const void * base) {
    std::lock_guard<std::mutex> lock(mutex);
    auto found=entries.find(base);
    return found==entries.end()?nullptr:reinterpret_cast<const void * const *>(found->second.pointers);
}
}
extern "C" const void * const * ggml_cuda_ds41_lookup_expert_pointers(const void * base) {
    return ds41_adaptive::lookup(base);
}
extern "C" bool ggml_cuda_ds41_register_expert_pointers(const void * base,size_t stride,int count) {
    if(!base||!stride||count<1||count>4096)return false;
    std::lock_guard<std::mutex> lock(ds41_adaptive::mutex);
    if(ds41_adaptive::entries.count(base))return false;
    ds41_adaptive::Entry entry;entry.count=count;
    if(cudaGetDevice(&entry.device)!=cudaSuccess)return false;
    std::vector<const void *> pointers(count);
    for(int i=0;i<count;++i)pointers[i]=(const uint8_t*)base+size_t(i)*stride;
    if(cudaMalloc((void **)&entry.pointers,size_t(count)*sizeof(void *))!=cudaSuccess)return false;
    if(cudaMemcpy(entry.pointers,pointers.data(),size_t(count)*sizeof(void *),cudaMemcpyHostToDevice)!=cudaSuccess){(void)cudaFree(entry.pointers);return false;}
    ds41_adaptive::entries.emplace(base,entry);return true;
}
extern "C" void ggml_cuda_ds41_unregister_expert_pointers(const void * base) {
    std::lock_guard<std::mutex> lock(ds41_adaptive::mutex);
    auto found=ds41_adaptive::entries.find(base);if(found==ds41_adaptive::entries.end())return;
    int old=-1;CUDA_CHECK(cudaGetDevice(&old));CUDA_CHECK(cudaSetDevice(found->second.device));
    CUDA_CHECK(cudaDeviceSynchronize());CUDA_CHECK(cudaFree(found->second.pointers));
    CUDA_CHECK(cudaSetDevice(old));ds41_adaptive::entries.erase(found);
}
extern "C" bool ggml_cuda_ds41_publish_expert_triple(const void * const * bases,
        const void * const * tables,int count,uint64_t epoch,void * stream) {
    if(!bases||!tables||count<1||epoch==UINT64_MAX)return false;
    std::lock_guard<std::mutex> lock(ds41_adaptive::mutex);
    ds41_adaptive::Entry * entries[3]={};int device=-1;
    if(cudaGetDevice(&device)!=cudaSuccess)return false;
    for(int j=0;j<3;++j){
        if(!tables[j])return false;
        auto found=ds41_adaptive::entries.find(bases[j]);
        if(found==ds41_adaptive::entries.end())return false;
        entries[j]=&found->second;
        if(entries[j]->count!=count||entries[j]->epoch!=epoch||entries[j]->device!=device)return false;
        for(int k=0;k<j;++k)if(bases[j]==bases[k])return false;
    }
    for(int j=0;j<3;++j)CUDA_CHECK(cudaMemcpyAsync(entries[j]->pointers,tables[j],
        size_t(count)*sizeof(void *),cudaMemcpyDeviceToDevice,(cudaStream_t)stream));
    for(auto entry:entries)entry->epoch=epoch+1;
    return true;
}
