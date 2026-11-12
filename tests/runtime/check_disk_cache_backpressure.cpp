#include "server/disk_prefix_cache.h"
#include "ggml-cpu.h"
#include <cassert>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
using namespace luce::common;
namespace fs=std::filesystem;
struct Backend final:ModelBackend {
    SnapshotRef ref;
    void print_ready_banner()const override{}
    bool park(ParkTarget)override{return true;}
    bool unpark(ParkTarget)override{return true;}
    bool is_target_parked()const override{return false;}
    GenerateResult generate_impl(const GenerateRequest&,const DaemonIO&)override{return {};}
    GenerateResult restore_and_generate_impl(int,const GenerateRequest&,const DaemonIO&)override{return {};}
    bool snapshot_save(int)override{return false;}
    void snapshot_free(int)override{}
    bool snapshot_used(int)const override{return bool(ref.ctx);}
    int snapshot_cur_pos(int)const override{return ref.cur_pos;}
    SnapshotRef snapshot_ref(int)const override{return ref;}
    bool handle_compress(const std::string&,const DaemonIO&)override{return false;}
    void free_drafter()override{}
    void shutdown()override{}
};
static OwnedSnapshot snapshot() {
    auto *ctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});assert(ctx);
    auto *tensor=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,1024);
    ggml_set_name(tensor,"test.state");
    auto *buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buf);
    ggml_backend_buffer_clear(buf,42);
    return {ctx,buf,8,-1};
}
int main() {
    char directory[]="/tmp/ds41-disk-backpressure-XXXXXX";assert(mkdtemp(directory));
    Backend backend;
    DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
    config.budget_bytes=1u<<20;config.max_pending_bytes=512;
    const std::vector<int32_t> first{1,2,3,4,5,6,7,8},second{9,2,3,4,5,6,7,8};
    {
        DiskPrefixCache cache(config,backend);
        cache.set_free_space_probe([]{return uint64_t(2)<<30;});assert(cache.init());
        assert(!cache.save_async(snapshot(),first));
        assert(cache.stats().backpressure_skips==1 && cache.stats().pending_bytes==0);
    }
    config.max_pending_bytes=2048;
    {
        DiskPrefixCache cache(config,backend);
        cache.set_free_space_probe([]{return uint64_t(2)<<30;});assert(cache.init());
        auto descriptor=snapshot();backend.ref={descriptor.ctx(),descriptor.buf(),8,-1};
        cache.learn_layout(0);
        fs::path layout;
        for(const auto &entry:fs::directory_iterator(directory))if(entry.is_directory())layout=entry.path();
        assert(!layout.empty());
        const auto hash=hash_prefix(first.data(),int(first.size()));
        std::string name;const char digits[]="0123456789abcdef";
        for(auto byte:hash){name+=digits[byte>>4];name+=digits[byte&15];}
        const auto fifo=layout/(name+".dkv.tmp");assert(mkfifo(fifo.c_str(),0600)==0);
        // The actual writer blocks opening this FIFO, independently of the
        // caller. Enqueueing another payload must decline without waiting for
        // the first write to complete. The old condition-variable wait hangs.
        assert(cache.save_async(snapshot(),first));
        const auto started=std::chrono::steady_clock::now();
        assert(!cache.save_async(snapshot(),second));
        assert(std::chrono::steady_clock::now()-started<std::chrono::seconds(1));
        assert(cache.stats().backpressure_skips==1 && cache.stats().backpressure_waits==0);
        const int reader=open(fifo.c_str(),O_RDONLY|O_NONBLOCK);assert(reader>=0);
        cache.drain(5);close(reader);
        assert(cache.stats().pending_bytes==0);
        backend.ref={};
    }
    fs::remove_all(directory);
}
