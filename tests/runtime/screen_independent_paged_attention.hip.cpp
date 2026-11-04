// Model-free private-kernel screen, not a production graph routing change.
// Full pipeline: selected-row sorting/bounds + mapped WMMA split5 + reduction.
#include "ggml-cuda/fattn.cu"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static void checked(hipError_t e){if(e!=hipSuccess){fprintf(stderr,"HIP: %s\n",hipGetErrorString(e));std::abort();}}
template<class T>struct Device {
    T *data=nullptr;size_t size=0;
    explicit Device(size_t n):size(n){checked(hipMalloc(&data,n*sizeof(T)));}
    ~Device(){if(data)(void)hipFree(data);}
    void set(const std::vector<T>&v){if(v.size()!=size)std::abort();checked(hipMemcpy(data,v.data(),size*sizeof(T),hipMemcpyHostToDevice));}
    std::vector<T> get(){std::vector<T> v(size);checked(hipMemcpy(v.data(),data,size*sizeof(T),hipMemcpyDeviceToHost));return v;}
};
__global__ void attention_evict(unsigned *data,size_t n){for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)data[i]=data[i]*1664525u+1013904223u;}
static float value(size_t i,unsigned salt){uint32_t x=uint32_t(i)+salt*0x9e3779b9u;x^=x>>16;x*=0x7feb352du;x^=x>>15;return (float(x&65535u)/65535.f-.5f)*.5f;}
int main(){
    constexpr int q=4,d=512,heads=64,raw=128,keep=512,splits=5;
    checked(hipSetDevice(0));
    Device<unsigned> evict((size_t(64)<<20)/sizeof(unsigned));checked(hipMemset(evict.data,0,evict.size*sizeof(unsigned)));
    for(int context:{65536,131072})for(int ratio:{1,2}){
        const int n=context/ratio,nkv=raw+n,page=128/ratio;
        std::vector<float> queries(size_t(d)*q*heads),raw_values(size_t(q)*raw*d),sink_values(heads);
        std::vector<half> compressed(size_t(q)*n*d),masks(size_t(q)*nkv,__float2half(-INFINITY));
        std::vector<int> maps(size_t(q)*n),selection(q*keep);
        for(size_t i=0;i<queries.size();++i)queries[i]=value(i,1);
        for(size_t i=0;i<raw_values.size();++i)raw_values[i]=value(i,2);
        for(size_t i=0;i<compressed.size();++i)compressed[i]=__float2half(value(i,3));
        for(int h=0;h<heads;++h)sink_values[h]=value(h,4)*8;
        for(int lane=0;lane<q;++lane){
            std::vector<int> pages(n/page);std::iota(pages.begin(),pages.end(),0);
            std::mt19937 rng(17+lane);std::shuffle(pages.begin(),pages.end(),rng);
            for(int row=0;row<n;++row)maps[size_t(lane)*n+row]=lane*n+pages[row/page]*page+row%page;
            const int visible=n-7*lane;
            for(int row=0;row<raw+visible;++row)masks[size_t(lane)*nkv+row]=__float2half(0.f);
            std::vector<int> candidates(n);std::iota(candidates.begin(),candidates.end(),0);
            std::shuffle(candidates.begin(),candidates.end(),rng);
            std::copy_n(candidates.begin(),keep,selection.begin()+lane*keep);
            // Explicitly retain an invisible candidate on later lanes. Sorting
            // and bounds must remove it before any mapped compressed read.
            if(lane)selection[lane*keep]=n-1;
        }
        Device<float> query(queries.size()),raw_kv(raw_values.size()),sinks(heads),out(size_t(q)*heads*d),partial(size_t(q)*heads*splits*(d+2));
        Device<half> keys(compressed.size()),mask(masks.size());Device<int> map(maps.size()),topk(selection.size());
        Device<int> rows(q*keep),counts(q),offsets(q*257),ranks(q*keep),bounds(q*4);
        query.set(queries);raw_kv.set(raw_values);sinks.set(sink_values);keys.set(compressed);mask.set(masks);map.set(maps);topk.set(selection);
        auto run=[&](bool batch,bool common_map=false){
            for(int first=0;first<q;first+=batch?q:1){const int count=batch?q:1;
                ds4_launch_indexed_rows_topk<half>(mask.data+size_t(first)*nkv,topk.data+first*keep,
                    rows.data+first*keep,counts.data+first,offsets.data+first*257,ranks.data+first*keep,
                    count,nkv,raw,keep,nullptr,bounds.data+first*4);
                ds4_inverse_rope_params rope{};
                ds4_flash_attn_d512_streaming_wmma_kernel<1,false,true,16,splits>
                    <<<dim3(count,heads/16,splits),dim3(32,16)>>>(partial.data+size_t(first)*heads*splits*(d+2),
                        query.data+first*d,d,size_t(q)*d,nullptr,mask.data+size_t(first)*nkv,sinks.data,
                        count,heads,nkv,1.f/std::sqrt(float(d)),bounds.data+first*4,
                        rows.data+first*keep,counts.data+first,keep,rope,nullptr,nullptr,
                        raw_kv.data+size_t(first)*raw*d,keys.data,map.data+size_t(first)*n,raw,
                        batch?size_t(raw)*d:0,batch&&!common_map?size_t(n):0);
                ds4_flash_attn_d512_indexed_split_stage2_kernel<splits>
                    <<<dim3(count,heads),256>>>(out.data+size_t(first)*heads*d,
                        partial.data+size_t(first)*heads*splits*(d+2),count,heads,rope,nullptr);
            }
            checked(hipGetLastError());
        };
        run(false);checked(hipDeviceSynchronize());const auto reference=out.get();
        run(true);checked(hipDeviceSynchronize());const auto actual=out.get();
        if(actual!=reference){fprintf(stderr,"MISMATCH context%d ratio%d\n",context,ratio);return 1;}
        for(float x:actual)if(!std::isfinite(x))return 1;
        // Demonstrate that this fixture catches the unsafe common-map shortcut.
        run(true,true);checked(hipDeviceSynchronize());if(out.get()==reference)return 1;
        // Change only slot3's raw history: other slots must remain bit exact.
        for(size_t i=size_t(3)*raw*d;i<raw_values.size();++i)raw_values[i]=value(i,19)*4;
        raw_kv.set(raw_values);run(true);checked(hipDeviceSynchronize());const auto isolated=out.get();
        if(!std::equal(reference.begin(),reference.begin()+size_t(3)*heads*d,isolated.begin())||
            std::equal(reference.begin()+size_t(3)*heads*d,reference.end(),isolated.begin()+size_t(3)*heads*d))return 1;
        if(raw_kv.get()!=raw_values||map.get()!=maps||query.get()!=queries||topk.get()!=selection)return 1;
        const auto keys_after=keys.get(),mask_after=mask.get();
        if(std::memcmp(keys_after.data(),compressed.data(),compressed.size()*sizeof(half))||
           std::memcmp(mask_after.data(),masks.data(),masks.size()*sizeof(half)))return 1;
        double timing[2][2]{};
        for(int cold=0;cold<2;++cold)for(int batch=0;batch<2;++batch){
            for(int warm=0;warm<3;++warm)run(batch);checked(hipDeviceSynchronize());
            hipEvent_t begin,end;checked(hipEventCreate(&begin));checked(hipEventCreate(&end));
            double elapsed=0;
            for(int iteration=0;iteration<20;++iteration){
                if(cold)attention_evict<<<1024,256>>>(evict.data,evict.size);
                checked(hipEventRecord(begin));run(batch);checked(hipEventRecord(end));checked(hipEventSynchronize(end));
                float ms;checked(hipEventElapsedTime(&ms,begin,end));elapsed+=ms;
            }
            checked(hipEventDestroy(begin));checked(hipEventDestroy(end));timing[cold][batch]=elapsed/20;
        }
        printf("independent context=%d ratio=%d q=4 heads=64 selected=512 raw=128 groups=1 splits=5 exact=1 common_map_rejected=1 slot_isolation=1 inputs_unchanged=1 warm_serial_ms=%.6f warm_q4_ms=%.6f warm_speedup=%.3f cold_serial_ms=%.6f cold_q4_ms=%.6f cold_speedup=%.3f\n",
            context,ratio,timing[0][0],timing[0][1],timing[0][0]/timing[0][1],timing[1][0],timing[1][1],timing[1][0]/timing[1][1]);fflush(stdout);
    }
}
