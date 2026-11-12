#include "server/disk_prefix_cache.h"
#include "ggml-cpu.h"
#include <cassert>
#include <filesystem>
#include <fcntl.h>
#include <random>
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
static void filesystem_work_does_not_hold_index_lock() {
    char directory[]="/tmp/ds41-disk-async-XXXXXX";assert(mkdtemp(directory));
    Backend backend;
    DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
    config.budget_bytes=1u<<20;config.max_pending_bytes=4096;config.ttl_seconds=8*3600;
    std::atomic<uint64_t> clock{100};
    std::mutex mutex;std::condition_variable condition;bool entered=false,released=false;
    const auto foreground=std::this_thread::get_id();
    const std::vector<int32_t> first{1,2,3,4,5,6,7,8},second{9,2,3,4,5,6,7,8};
    {
        DiskPrefixCache cache(config,backend);
        cache.set_clock([&]{return clock.load();});
        cache.set_free_space_probe([&]{
            if(std::this_thread::get_id()!=foreground) {
                std::unique_lock<std::mutex> lock(mutex);entered=true;condition.notify_all();
                condition.wait_for(lock,std::chrono::seconds(3),[&]{return released;});
            }
            return uint64_t(2)<<30;
        });
        assert(cache.init());assert(cache.save_async(snapshot(),first));
        {std::unique_lock<std::mutex> lock(mutex);
         assert(condition.wait_for(lock,std::chrono::seconds(1),[&]{return entered;}));}
        // Slow filesystem-space sampling is on the actual writer, with its
        // index mutex released. Probe, metrics and another enqueue still work.
        auto started=std::chrono::steady_clock::now();
        assert(cache.longest_prefix(first).len==8);
        assert(cache.stats().pending_bytes>0);
        assert(cache.save_async(snapshot(),second));
        assert(std::chrono::steady_clock::now()-started<std::chrono::seconds(1));
        {std::lock_guard<std::mutex> lock(mutex);released=true;}condition.notify_all();
        cache.drain(5);assert(cache.stats().writes==2);
        clock=100+7*3600;
        auto restored=cache.load(first);assert(!restored.empty());
        auto *tensor=ggml_get_tensor(restored.ctx(),"test.state");assert(tensor);
        std::vector<uint8_t> data(1024);ggml_backend_tensor_get(tensor,data.data(),0,data.size());
        for(auto byte:data)assert(byte==42);
        cache.drain(5); // includes asynchronous last-used persistence
    }
    {
        DiskPrefixCache cache(config,backend);clock=100+10*3600;
        cache.set_clock([&]{return clock.load();});
        cache.set_free_space_probe([]{return uint64_t(2)<<30;});
        assert(cache.init());
        assert(!cache.load(first).empty()); // Touch survived a clean restart.
        clock=100+19*3600;
        assert(cache.load(first).empty()); // Eight-hour idle TTL expires.
        cache.drain(5);assert(cache.entry_count()==0);
    }
    fs::remove_all(directory);
}
static void mixed_expiry_and_eviction() {
    char directory[]="/tmp/ds41-disk-churn-XXXXXX";assert(mkdtemp(directory));
    Backend backend;DiskCacheConfig config;config.cache_dir=directory;
    config.min_tokens=1;config.budget_bytes=4096;config.max_pending_bytes=8192;config.ttl_seconds=10;
    std::atomic<uint64_t> clock{100};std::mt19937 random(1937);
    {
        DiskPrefixCache cache(config,backend);cache.set_clock([&]{return clock.load();});
        cache.set_free_space_probe([]{return uint64_t(2)<<30;});assert(cache.init());
        for(int i=0;i<100;++i) {
            clock+=i%7==0?11:1;
            const std::vector<int32_t> key{int32_t(random()%20+1),2,3,4,5,6,7,8};
            cache.save_async(snapshot(),key);
            cache.longest_prefix(key);
            if(i%3==0) {
                auto value=cache.load(key);
                if(!value.empty()) {
                    auto *tensor=ggml_get_tensor(value.ctx(),"test.state");assert(tensor);
                    uint8_t byte=0;ggml_backend_tensor_get(tensor,&byte,0,1);assert(byte==42);
                }
            }
            assert(cache.stats().pending_bytes<=config.max_pending_bytes);
            assert(cache.total_bytes()<=config.budget_bytes);
        }
        cache.drain(5);assert(cache.stats().pending_bytes==0);
    }
    fs::remove_all(directory);
}
int main() {
    mixed_expiry_and_eviction();
    filesystem_work_does_not_hold_index_lock();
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
        // Layout learning is memory-only. Only the real writer creates its
        // directory; first publish a distinct warmup key to locate that path.
        const std::vector<int32_t> warmup{10,2,3,4,5,6,7,8};
        assert(cache.save_async(snapshot(),warmup));cache.drain(5);
        assert(cache.stats().writes==1);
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
