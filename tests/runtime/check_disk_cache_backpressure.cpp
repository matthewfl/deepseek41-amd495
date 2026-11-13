#include "server/disk_prefix_cache.h"
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_prefix_snapshot.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "ggml-cpu.h"
#include "common/pinned_snapshot_buffer.h"
#include "common/concurrency/seq_slot_manager.h"
#include "common/mandatory_workspace_cuda_provider.h"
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
    bool hide_reference=false,deny_layout=false;
    ggml_context *snapshot_layout_context(int) override {return deny_layout?nullptr:ref.ctx;}
    bool snapshot_host_export_supported()const override {return true;}
    OwnedSnapshot snapshot_copy_to_host(int slot) override {
        if(!hide_reference)return ModelBackend::snapshot_copy_to_host(slot);
        return ref.ctx?OwnedSnapshot::clone_to_host(ref.ctx,ref.cur_pos,ref.last_tok,
            [this](ggml_context *ctx){return allocate_snapshot_host_buffer(ctx);}):OwnedSnapshot{};
    }
    bool deny_host_allocation=false,throw_host_allocation=false;
    bool throw_adoption=false;
    OwnedSnapshot adopted;
    bool snapshot_adopt(int,ggml_context *ctx,ggml_backend_buffer_t buffer,int pos,int32_t last) override {
        if(throw_adoption)throw std::bad_alloc();
        adopted=OwnedSnapshot(ctx,buffer,pos,last);return true;
    }
    std::atomic<int> host_allocation_calls{0};
    std::shared_ptr<std::atomic<int>> host_unmaps=std::make_shared<std::atomic<int>>(0);
    ggml_backend_buffer_t allocate_snapshot_host_buffer(ggml_context *ctx) override {
        ++host_allocation_calls;
        if(throw_host_allocation)throw std::bad_alloc();
        if(deny_host_allocation)return nullptr;
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        size_t bytes=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,ggml_backend_cpu_buffer_type());
        bytes=(bytes+page-1)/page*page;
        return allocate_pinned_snapshot_context(ctx,{std::make_shared<int>(1),bytes,
            [counter=host_unmaps](bool released){assert(released);++*counter;}});
    }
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
    SnapshotRef snapshot_ref(int)const override{return hide_reference?SnapshotRef{}:ref;}
    bool handle_compress(const std::string&,const DaemonIO&)override{return false;}
    void free_drafter()override{}
    void shutdown()override{}
};
static OwnedSnapshot snapshot(uint8_t pattern=42) {
    auto *ctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});assert(ctx);
    auto *tensor=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,1024);
    ggml_set_name(tensor,"test.state");
    auto *buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buf);
    ggml_backend_buffer_clear(buf,pattern);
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
        backend.deny_host_allocation=true;bool pending_retry=false;
        assert(cache.load(first,&pending_retry).empty()&&pending_retry);
        assert(cache.entry_count()==2);
        backend.deny_host_allocation=false;
        {std::lock_guard<std::mutex> lock(mutex);released=true;}condition.notify_all();
        cache.drain(5);assert(cache.stats().writes==2);
        backend.deny_host_allocation=true;
        bool retry=false;
        assert(cache.load(first,&retry).empty()&&retry);
        assert(cache.entry_count()==2&&cache.longest_prefix(first).len==8);
        assert(cache.stats().load_deferred==2&&cache.stats().load_failures==0);
        backend.deny_host_allocation=false;backend.throw_host_allocation=true;
        retry=false;
        assert(cache.load(first,&retry).empty()&&retry&&cache.entry_count()==2);
        assert(cache.stats().load_deferred==3&&cache.stats().load_failures==0);
        backend.throw_host_allocation=false;
        clock=100+7*3600;
        auto restored=cache.load(first);assert(!restored.empty());
        auto *tensor=ggml_get_tensor(restored.ctx(),"test.state");assert(tensor);
        std::vector<uint8_t> data(1024);ggml_backend_tensor_get(tensor,data.data(),0,data.size());
        for(auto byte:data)assert(byte==42);
        auto *original_ctx=restored.ctx();
        backend.throw_adoption=true;retry=false;
        assert(!cache.try_adopt(restored,1,&retry)&&retry);
        assert(restored.ctx()==original_ctx&&cache.entry_count()==2);
        assert(cache.stats().load_deferred==4&&cache.stats().load_failures==0);
        backend.throw_adoption=false;retry=true;
        assert(cache.try_adopt(restored,1,&retry)&&!retry&&restored.empty());
        assert(backend.adopted.ctx()==original_ctx); // Same allocation, no reload/copy.
        backend.adopted={};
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
static void native_paged_snapshot_round_trip() {
    auto *ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});assert(ctx);
    DeepSeek4PagedCache target;target.plan.max_ctx=1024;target.plan.physical_blocks=8;
    target.layers.resize(1);auto &layer=target.layers[0];layer.ratio=2;
    layer.comp_kv=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,4,512);
    layer.index_comp_kv=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,2,512);
    auto *buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buffer);
    for(auto *plane:{layer.comp_kv,layer.index_comp_kv}) {
        std::vector<uint8_t> values(ggml_nbytes(plane));
        for(size_t i=0;i<values.size();++i)values[i]=uint8_t(i*17+i/7);
        ggml_backend_tensor_set(plane,values.data(),0,values.size());
    }
    const uint32_t pages[]{6,2,7,0,5};
    const auto chunk_bytes=deepseek4_paged_prefix_chunk_bytes(target);
    std::vector<uint8_t> expected(2*chunk_bytes);
    deepseek4_paged_prefix_pack_chunk(target,pages,5,512,expected.data(),chunk_bytes);
    deepseek4_paged_prefix_pack_chunk(target,pages+4,1,128,expected.data()+chunk_bytes,chunk_bytes);
    auto features=std::make_shared<std::vector<float>>(24,1.25f);
    DeepSeek4PagedTargetFeatures tail{636,4,6,features->data(),features};
    std::vector<uint8_t> rolling(deepseek4_paged_prefix_state_bytes(target),0x42);
    auto *frame_ctx=ggml_init({ggml_tensor_overhead()*8+4096,nullptr,true});assert(frame_ctx);
    define_deepseek4_prefix_snapshot(frame_ctx,target,640,tail);
    auto *frame_buf=ggml_backend_alloc_ctx_tensors_from_buft(frame_ctx,ggml_backend_cpu_buffer_type());assert(frame_buf);
    pack_deepseek4_prefix_snapshot(frame_ctx,target,pages,5,640,rolling.data(),rolling.size(),tail);
    char directory[]="/tmp/ds41-native-disk-XXXXXX";assert(mkdtemp(directory));
    Backend backend;DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
    config.budget_bytes=1u<<20;config.max_pending_bytes=1u<<20;
    {
        DiskPrefixCache disk(config,backend);disk.set_free_space_probe([]{return uint64_t(2)<<30;});
        assert(disk.init());std::vector<int32_t> key(640);
        for(size_t i=0;i<key.size();++i)key[i]=int32_t(i);
        assert(disk.save_async(OwnedSnapshot(frame_ctx,frame_buf,640,-1),key));
        disk.drain(5);assert(disk.stats().writes==1);
        ggml_backend_buffer_clear(buffer,0); // The source KV no longer exists.
        auto restored=disk.load(key);assert(!restored.empty());
        DeepSeek4PrefixSnapshotView view;std::string error;
        assert(inspect_deepseek4_prefix_snapshot(restored.ctx(),target,640,6,4,view,error));
        assert(std::memcmp(view.chunks,expected.data(),expected.size())==0);
        assert(std::memcmp(view.rolling_state,rolling.data(),rolling.size())==0);
        assert(std::memcmp(view.features,features->data(),24*sizeof(float))==0);
        target.pool=std::make_unique<PagedKvPool>(8,1,128);
        PagedKvSequenceHandle active;
        assert(target.pool->acquire_reserved(1,384,active)==PagedKvStatus::Ok);
        PagedKvPrefix imported;
        assert(materialize_deepseek4_prefix_snapshot(restored.ctx(),target,640,6,4,imported,error)==PagedKvStatus::Ok);
        assert(backend.host_allocation_calls==1&&*backend.host_unmaps==0);
        restored.reset(); // GPU/cache pages are independent of disk-read memory.
        assert(*backend.host_unmaps==1);
        std::vector<uint8_t> actual(expected.size());
        deepseek4_paged_prefix_pack_chunk(target,imported.pages().data(),5,512,actual.data(),chunk_bytes);
        deepseek4_paged_prefix_pack_chunk(target,imported.pages().data()+4,1,128,actual.data()+chunk_bytes,chunk_bytes);
        assert(actual==expected&&target.pool->active_sequence_count()==1);
        imported.reset();assert(target.pool->release(active)==PagedKvStatus::Ok);
        // Exercise the exact production slot-restore helper: it consumes the
        // admitted prompt reservation instead of allocating a second prefix.
        target.plan.slots=1;target.engram_tokens.resize(1);
        SeqSlotManager slots(*target.pool,1024);auto prompt=key;prompt.push_back(11);
        auto admitted=slots.admit(2,prompt,SamplerCfg{});
        assert(admitted.status==SeqEngine::AdmitResult::Status::admitted);
        restored=disk.load(key);assert(!restored.empty());
        std::vector<uint32_t> table;
        const auto resumed=restore_deepseek4_prefix_snapshot_to_slot(restored.ctx(),target,
            slots,admitted.slot,640,6,4,table);
        assert(slots.slot(admitted.slot).cur_pos==640&&table.size()==5);
        deepseek4_paged_prefix_pack_chunk(target,table.data(),5,512,actual.data(),chunk_bytes);
        deepseek4_paged_prefix_pack_chunk(target,table.data()+4,1,128,actual.data()+chunk_bytes,chunk_bytes);
        assert(actual==expected&&resumed.feature_rows==4);
        std::vector<uint8_t> state(rolling.size());
        deepseek4_paged_prefix_save(target,uint32_t(admitted.slot),state.data(),state.size());
        assert(state==rolling);
        assert(slots.append_prefill(admitted.slot,1).ok);
        slots.retire(admitted.slot);
    }
    fs::remove_all(directory);ggml_backend_buffer_free(buffer);ggml_free(ctx);
}
static void admitted_pin_lifetime() {
    auto metadata=PinnedOwnerPool::create(1u<<20);
    auto bank=MandatoryWorkspaceBank::create_pinned(metadata,1u<<20);
    auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,4096,metadata);
    auto *ctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});assert(ctx);
    ggml_new_tensor_1d(ctx,GGML_TYPE_I8,1024);
    const auto baseline=bank->snapshot().used;
    auto ticket=provider->reserve(4096,ggml_cuda_workspace_kind::HostGraphBuffer);assert(ticket);
    assert(bank->snapshot().pending==4096);
    auto *buffer=allocate_admitted_pinned_snapshot_context(ctx,4096,std::move(ticket));assert(buffer);
    assert(bank->snapshot().physical==4096&&bank->snapshot().pending==0);
    ggml_backend_buffer_free(buffer);
    assert(bank->snapshot().physical==0&&bank->snapshot().used==baseline);
    // An under-admitted mapping fails without materializing or leaking credit.
    ggml_free(ctx);ctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});assert(ctx);
    ggml_new_tensor_1d(ctx,GGML_TYPE_I8,1024);
    ticket=provider->reserve(1,ggml_cuda_workspace_kind::HostGraphBuffer);assert(ticket);
    assert(!allocate_admitted_pinned_snapshot_context(ctx,1,std::move(ticket)));
    assert(bank->snapshot().pending==0&&bank->snapshot().used==baseline);
    ggml_free(ctx);provider->context_destroyed();assert(bank->snapshot().used==0);
}
static void independent_host_copy_hook() {
    Backend backend;auto original=snapshot();
    backend.ref={original.ctx(),original.buf(),original.cur_pos(),original.last_tok()};
    auto copy=backend.snapshot_copy_to_host(0);assert(!copy.empty());
    assert(backend.host_allocation_calls==1&&*backend.host_unmaps==0);
    backend.ref={};original.reset();
    auto *tensor=ggml_get_tensor(copy.ctx(),"test.state");assert(tensor);
    std::vector<uint8_t> bytes(1024);ggml_backend_tensor_get(tensor,bytes.data(),0,bytes.size());
    for(auto byte:bytes)assert(byte==42);
    copy.reset();assert(*backend.host_unmaps==1);
}
static void layout_does_not_require_readable_snapshot_ref() {
    Backend backend;auto original=snapshot();
    backend.ref={original.ctx(),original.buf(),8,-1};backend.hide_reference=true;
    assert(!backend.snapshot_ref(0).ctx);
    char directory[]="/tmp/ds41-layout-only-XXXXXX";assert(mkdtemp(directory));
    DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
    config.budget_bytes=1u<<20;config.max_pending_bytes=1u<<20;
    {
        DiskPrefixCache disk(config,backend);disk.set_free_space_probe([]{return uint64_t(2)<<30;});
        assert(disk.init());backend.deny_layout=true;disk.learn_layout(0);
        assert(!disk.disabled()); // Temporary descriptor pressure is not lack of support.
        backend.deny_layout=false;
        const std::vector<int32_t> key{1,2,3,4,5,6,7,8};
        assert(disk.save(0,key));disk.drain(5);assert(disk.stats().writes==1);
        backend.ref={};original.reset();
        auto restored=disk.load(key);assert(!restored.empty());
        auto *tensor=ggml_get_tensor(restored.ctx(),"test.state");assert(tensor);
        uint8_t byte=0;ggml_backend_tensor_get(tensor,&byte,0,1);assert(byte==42);
    }
    fs::remove_all(directory);
}
static void execution_profile_domains() {
    char directory[]="/tmp/ds41-disk-profiles-XXXXXX"; assert(mkdtemp(directory));
    Backend backend;
    DiskCacheConfig config; config.cache_dir=directory; config.min_tokens=1;
    config.budget_bytes=1u<<20; config.max_pending_bytes=16384;
    const std::vector<int32_t> ids{1,2,3,4,5,6,7,8};
    const ServingProfile profiles[]{ServingProfile::full,ServingProfile::fast_1bit,
                                    ServingProfile::fast_2bit};
    for (int restart=0;restart<2;++restart) {
        DiskPrefixCache cache(config,backend);
        cache.set_free_space_probe([]{return uint64_t(2)<<30;});
        assert(cache.init());
        if (!restart) {
            for (int i=0;i<3;++i) {
                assert(cache.load(ids,nullptr,profiles[i]).empty());
                assert(cache.save_async(snapshot(42+i),ids,"",profiles[i]));
            }
            cache.drain(5);
            assert(cache.stats().writes==3);
        }
        assert(cache.entry_count()==3);
        for (int i=0;i<3;++i) {
            assert(cache.longest_prefix(ids,nullptr,profiles[i]).len==8);
            auto restored=cache.load(ids,nullptr,profiles[i]);
            assert(!restored.empty());
            auto *tensor=ggml_get_tensor(restored.ctx(),"test.state"); assert(tensor);
            std::vector<uint8_t> data(1024);
            ggml_backend_tensor_get(tensor,data.data(),0,data.size());
            for (auto value:data) assert(value==42+i);
        }
        assert(cache.stats().load_failures==0);
        cache.drain(5);
    }
    fs::remove_all(directory);
}

int main() {
    execution_profile_domains();
    layout_does_not_require_readable_snapshot_ref();
    independent_host_copy_hook();
    admitted_pin_lifetime();
    native_paged_snapshot_round_trip();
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
