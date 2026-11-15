#include "server/http_server.h"
#include "engine/luce_engine.h"
#include "gguf.h"
#include "fake_serving_backend.h"
#include "common/concurrency/seq_slot_manager.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <ifaddrs.h>
#include <fstream>
#include <future>
#include <condition_variable>
#include <map>
#include <sys/socket.h>
#include <unistd.h>

using namespace luce::common;
using namespace std::chrono_literals;

namespace luce::common {
struct HttpServerTestAccess {
    static void serve(HttpServer & server, int fd) { server.handle_client(fd); }
    static bool has_pending(HttpServer & server) { return server.has_pending_jobs(); }
    static void set_inline_clock(HttpServer &server,std::function<std::chrono::steady_clock::time_point()> clock) {
        server.prefix_cache_.set_inline_clock(std::move(clock));
    }
};
} // namespace luce::common


namespace {
// Actual scheduler-facing slot/KV ownership, replacing only numerical model
// execution. Two requests must coexist before any token can be returned.
struct ConcurrentFixture final : SeqEngine {
    PagedKvPool pool{1024,2,16};
    SeqSlotManager slots{pool,1024};
    std::atomic<int> admissions{0},retirements{0},batched_steps{0},q1_retries{0};
    int slot_count() const override{return 2;}
    int max_context() const override{return 1024;}
    AdmitResult admit(uint64_t id,const std::vector<int32_t>&prompt,const SamplerCfg&sampler) override {
        auto result=slots.admit(id,prompt,sampler);
        if(result.status==AdmitResult::Status::admitted)++admissions;
        return result;
    }
    StepPlanLimits step_plan_limits(int decoders) const override{return {2-decoders,64,128,1};}
    bool reserve_decode(const StepPlan &plan) override {
        std::vector<int> growth(2);
        if (!plan.decode.empty() && q1_retries == 0 &&
            std::any_of(plan.decode.begin(), plan.decode.end(), [](auto row) { return row.allow_speculation; })) {
            ++q1_retries; return false; // no reservation or sampling on failure
        }
        for(auto row:plan.decode) growth[row.slot]=row.allow_speculation ? std::min(3,row.max_new_tokens) : 1;
        return slots.reserve_decode(growth);
    }
    StepResult step(const StepPlan &plan) override {
        StepResult result;
        if(admissions.load()<2) {
            for (auto row : plan.prefills) { PrefillOutput out; out.slot=row.slot; result.prefills.push_back(out); }
            std::this_thread::sleep_for(1ms); return result;
        }
        if(plan.decode.size()==2)++batched_steps;
        for(auto row:plan.prefills) {
            const int remaining=slots.slot(row.slot).prompt_len-slots.slot(row.slot).cur_pos;
            auto appended=slots.append_prefill(row.slot,std::min(row.max_tokens,remaining));
            assert(appended.ok);
            PrefillOutput output;output.slot=row.slot;
            output.tokens_advanced=std::min(row.max_tokens,remaining);
            result.prefill_service_us+=1;
            if(slots.slot(row.slot).cur_pos==slots.slot(row.slot).prompt_len) {
                slots.commit_prefill(row.slot);output.status=PrefillOutput::Status::completed;output.token=0;
            }
            result.prefills.push_back(output);
        }
        for(auto row:plan.decode) {
            const int width = row.allow_speculation ? std::min(3,row.max_new_tokens) : 1;
            const int retained = std::min(2,width);
            const int32_t fed[]{row.token,0,0};
            auto round=slots.reserve_target_round(row.slot,fed,width);
            assert(round && round.commit(retained));
            DecodeOutput output;output.slot=row.slot;output.token=0;
            output.committed_tokens.assign(size_t(retained-1),0);
            output.spec_accepted=uint64_t(retained-1);
            output.spec_proposed=uint64_t(width-1);
            result.decode.push_back(output);
        }
        return result;
    }
    void retire(int slot) override{if(slots.is_active(slot))++retirements;slots.retire(slot);}
    bool token_is_eos(int32_t)const override{return false;}
};
// Real HTTP/scheduler/cache policy with only numerical execution replaced.
struct CompletionFixture : SeqEngine {
    struct State {
        bool active = false;
        int position = 0;
        std::vector<int32_t> prompt, consumed;
        PrefixCaptureTicket pending;
    } state[2];
    std::map<uint64_t, std::vector<int32_t>> payloads;
    std::vector<int32_t> last_completion;
    std::atomic<bool> hold_decode{false};
    std::atomic<int> completions{0}, restores{0}, retirements{0}, prefilled_rows{0}, decoded_rows{0};
    int slot_count() const override { return 2; }
    int max_context() const override { return 1024; }
    bool supports_prefix_store() const override { return true; }
    size_t estimate_prefix_store_bytes(int tokens) const override { return 64 + size_t(tokens) * 4; }
    AdmitResult admit(uint64_t id, const std::vector<int32_t> &prompt,
                      const SamplerCfg &sampler) override {
        return admit_with_prefix(id, prompt, sampler, {});
    }
    AdmitResult admit_with_prefix(uint64_t, const std::vector<int32_t> &prompt,
                                  const SamplerCfg &, const PrefixStorePlan &plan) override {
        AdmitResult result;
        int slot = 0;
        while (slot < 2 && state[slot].active) ++slot;
        if (slot == 2) { result.status = AdmitResult::Status::busy; return result; }
        auto &current = state[slot];
        current = {};
        current.active = true;
        current.prompt = prompt;
        current.pending = plan.capture;
        result.status = AdmitResult::Status::admitted;
        result.slot = slot;
        result.prefix_store.capture = plan.capture;
        if (plan.restore.valid()) {
            result.prefix_store.restore_attempted = true;
            const auto found = payloads.find(plan.restore.id);
            if (found != payloads.end() && int(found->second.size()) == plan.restore.tokens &&
                found->second.size() < prompt.size() &&
                std::equal(found->second.begin(), found->second.end(), prompt.begin())) {
                current.consumed = found->second;
                current.position = int(current.consumed.size());
                result.prefix_store.restored = plan.restore;
                ++restores;
            } else result.prefix_store.invalidated = plan.restore;
        }
        return result;
    }
    StepPlanLimits step_plan_limits(int decoders) const override { return {2-decoders,64,128,1}; }
    virtual PrefixStoreEvent save(int slot, PrefixCaptureTicket ticket) {
        auto &current = state[slot];
        assert(current.position == ticket.checkpoint.tokens);
        payloads[ticket.checkpoint.id] = current.consumed;
        PrefixStoreEvent result;
        result.status = PrefixStoreEvent::Status::saved;
        result.ticket = ticket;
        result.bytes = estimate_prefix_store_bytes(current.position);
        result.elapsed_us = 1;
        return result;
    }
    StepResult step(const StepPlan &plan) override {
        StepResult result;
        for (auto row : plan.prefills) {
            auto &current = state[row.slot];
            int end = std::min(int(current.prompt.size()), current.position + row.max_tokens);
            if (current.pending.valid()) end = std::min(end, current.pending.checkpoint.tokens);
            const int advanced=end-current.position;
            prefilled_rows += advanced;
            current.position = end;
            current.consumed.assign(current.prompt.begin(), current.prompt.begin() + end);
            PrefillOutput output;
            output.slot = row.slot;
            output.tokens_advanced=advanced;
            result.prefill_service_us+=1;
            if (current.pending.valid() && end == current.pending.checkpoint.tokens) {
                output.prefix_store = save(row.slot, current.pending);
                current.pending = {};
            }
            if (end == int(current.prompt.size())) {
                output.status = PrefillOutput::Status::completed;
                output.token = 0;
            }
            result.prefills.push_back(output);
        }
        for (auto row : plan.decode) {
            auto &current = state[row.slot];
            const int width = row.allow_speculation ? std::min(3, row.max_new_tokens) : 1;
            current.consumed.push_back(row.token);
            current.consumed.insert(current.consumed.end(), size_t(width - 1), 0);
            current.position += width;
            decoded_rows += width;
            DecodeOutput output;
            output.slot = row.slot;
            output.token = 0;
            output.committed_tokens.assign(size_t(width - 1), 0);
            output.spec_accepted = uint64_t(width - 1);
            output.spec_proposed = uint64_t(width - 1);
            result.decode.push_back(output);
            while (hold_decode.load()) std::this_thread::sleep_for(1ms);
        }
        return result;
    }
    int completion_prefix_tokens(int slot, const std::vector<int32_t> &delivered) const override {
        const auto &current = state[slot];
        return delivered_completion_prefix_tokens(current.position, int(current.prompt.size()),
                                                   current.consumed, delivered);
    }
    PrefixStoreEvent capture_completion_prefix(int slot, PrefixCaptureTicket ticket) override {
        auto result = save(slot, ticket);
        last_completion = state[slot].consumed;
        ++completions;
        return result;
    }
    void discard_prefix_store(PrefixStoreRef ref) override { payloads.erase(ref.id); }
    void retire(int slot) override { state[slot].active = false; ++retirements; }
    bool token_is_eos(int32_t) const override { return false; }
};
// Real disk reader/adoption plus an injected capacity retry. The second
// attempt must see the same owned frame, without another read or adoption.
struct DiskRetryBackend final : ModelBackend {
    SeqEngine *engine=nullptr;
    OwnedSnapshot staged;
    int stage_slot=-1;
    std::atomic<int> adoptions{0}, frees{0};
    std::atomic<int> adoption_attempts{0};
    ggml_context *first_adoption_ctx=nullptr;
    SeqEngine *seq_engine() override {return engine;}
    GenerateResult generate_impl(const GenerateRequest &,const DaemonIO &) override {std::abort();}
    GenerateResult restore_and_generate_impl(int,const GenerateRequest &,const DaemonIO &) override {std::abort();}
    bool handle_compress(const std::string &,const DaemonIO &) override {return false;}
    void print_ready_banner() const override {}
    bool park(ParkTarget) override {return true;}
    bool unpark(ParkTarget) override {return true;}
    bool is_target_parked() const override {return false;}
    bool snapshot_save(int) override {return false;}
    void snapshot_free(int slot) override {
        if(slot==stage_slot) {staged={};stage_slot=-1;++frees;}
    }
    bool snapshot_used(int slot) const override {return slot==stage_slot&&!staged.empty();}
    int snapshot_cur_pos(int slot) const override {return snapshot_used(slot)?staged.cur_pos():0;}
    bool snapshot_adopt(int slot,ggml_context *ctx,ggml_backend_buffer_t buf,int pos,int32_t last) override {
        if(++adoption_attempts==1) {first_adoption_ctx=ctx;throw std::bad_alloc();}
        assert(ctx==first_adoption_ctx); // Temporary metadata denial must not reread the file.
        assert(staged.empty());staged=OwnedSnapshot(ctx,buf,pos,last);stage_slot=slot;++adoptions;return true;
    }
    void free_drafter() override {}
    void shutdown() override {}
};
struct DiskRetryFixture final : CompletionFixture {
    DiskRetryBackend &backend;
    int attempts=0;
    explicit DiskRetryFixture(DiskRetryBackend &value):backend(value) {}
    bool prefix_store_in_backend_snapshots() const override {return true;}
    AdmitResult admit_with_prefix(uint64_t id,const std::vector<int32_t>&prompt,
            const SamplerCfg &sampler,const PrefixStorePlan &plan) override {
        assert(plan.restore.valid()&&plan.restore.tokens==3);
        assert(backend.snapshot_used(int(plan.restore.id)-1));
        assert(backend.adoptions==1);
        if(++attempts==1) {AdmitResult out;out.status=AdmitResult::Status::busy;return out;}
        payloads[plan.restore.id]={0,1,2};
        return CompletionFixture::admit_with_prefix(id,prompt,sampler,plan);
    }
};
// A real disk reader held at its host-allocation boundary. Only the reader
// waits on this barrier; the scheduler and unrelated HTTP requests stay free.
struct FairDiskBackend final : ModelBackend {
    SeqEngine *engine=nullptr;
    OwnedSnapshot staged;
    int stage_slot=-1;
    std::mutex gate_mutex;
    std::condition_variable gate;
    bool release_reader=false;
    std::atomic<bool> block_reader{false},reader_entered{false};
    std::atomic<int> reader_allocations{0},adoptions{0},frees{0};
    SeqEngine *seq_engine() override {return engine;}
    GenerateResult generate_impl(const GenerateRequest &,const DaemonIO &) override {std::abort();}
    GenerateResult restore_and_generate_impl(int,const GenerateRequest &,const DaemonIO &) override {std::abort();}
    bool handle_compress(const std::string &,const DaemonIO &) override {return false;}
    void print_ready_banner() const override {}
    bool park(ParkTarget) override {return true;}
    bool unpark(ParkTarget) override {return true;}
    bool is_target_parked() const override {return false;}
    bool snapshot_save(int) override {return false;}
    ggml_backend_buffer_t allocate_snapshot_host_buffer(ggml_context *ctx) override {
        ++reader_allocations;
        if(block_reader.load()) {
            std::unique_lock<std::mutex> lock(gate_mutex);
            reader_entered.store(true);gate.notify_all();
            gate.wait(lock,[&]{return release_reader;});
        }
        return ModelBackend::allocate_snapshot_host_buffer(ctx);
    }
    void unblock_reader() {
        std::lock_guard<std::mutex> lock(gate_mutex);release_reader=true;gate.notify_all();
    }
    void snapshot_free(int slot) override {
        if(slot==stage_slot) {staged={};stage_slot=-1;++frees;}
    }
    bool snapshot_used(int slot) const override {return slot==stage_slot&&!staged.empty();}
    int snapshot_cur_pos(int slot) const override {return snapshot_used(slot)?staged.cur_pos():0;}
    bool snapshot_adopt(int slot,ggml_context *ctx,ggml_backend_buffer_t buf,int pos,int32_t last) override {
        assert(staged.empty());staged=OwnedSnapshot(ctx,buf,pos,last);stage_slot=slot;++adoptions;return true;
    }
    void free_drafter() override {}
    void shutdown() override {}
};
struct FairDiskFixture final : CompletionFixture {
    FairDiskBackend &backend;
    std::atomic<bool> hold_disk_admission{true};
    std::atomic<int> busy_attempts{0},cold_admissions{0},cancellations{0};
    std::atomic<uint64_t> disk_admission_id{0},first_cold_id{0},second_cold_id{0},cancelled_id{0};
    explicit FairDiskFixture(FairDiskBackend &b):backend(b) {}
    bool prefix_store_in_backend_snapshots() const override {return true;}
    void cancel_pending_admission(uint64_t id) override {
        assert(id && id==disk_admission_id.load());
        assert(id!=first_cold_id.load() && id!=second_cold_id.load());
        cancelled_id=id;assert(cancellations.fetch_add(1)==0);
    }
    AdmitResult admit_with_prefix(uint64_t id,const std::vector<int32_t>&prompt,
            const SamplerCfg &sampler,const PrefixStorePlan &plan) override {
        const bool disk_prompt=prompt.size()>=3 && prompt[0]==0&&prompt[1]==1&&prompt[2]==2;
        if(disk_prompt) {
            const auto previous=disk_admission_id.load();
            if(previous)assert(id==previous);else disk_admission_id=id;
            assert(id && id!=first_cold_id.load() && id!=second_cold_id.load());
            assert(plan.restore.valid()&&plan.restore.tokens==3);
            assert(backend.snapshot_used(int(plan.restore.id)-1));
            if(hold_disk_admission.load()) {
                ++busy_attempts;AdmitResult result;result.status=AdmitResult::Status::busy;return result;
            }
            payloads[plan.restore.id]={0,1,2};
        }
        auto result=CompletionFixture::admit_with_prefix(id,prompt,sampler,plan);
        if(!disk_prompt && result.status==AdmitResult::Status::admitted) {
            assert(id && id!=disk_admission_id.load());
            auto &record=prompt.front()==1?first_cold_id:second_cold_id;
            record=id;++cold_admissions;
        }
        return result;
    }
};

// Emulate native paged transport: no readable SnapshotRef and no classic
// snapshot-slot completion shortcut. Numerical inference alone is replaced.
struct NativeTransportFixture final : ModelBackend, CompletionFixture {
    std::map<int,std::vector<int32_t>> displaced;
    OwnedSnapshot layout;
    std::atomic<int> imported{0},exported{0},displaced_exports{0};
    bool inject_capacity_retry=false,reclaim_pending=false,reclamation_verified=false;
    bool inject_step_pressure=false,step_reclamation_verified=false;
    size_t step_before_reclaim=0;
    int step_pressure_retries=0;
    std::atomic<bool> host_pressure{false};
    bool idle_cache_under_memory_pressure() const override {return host_pressure.load();}
    size_t before_reclaim=0;
    int capacity_retries=0;
    bool consume_prefix_reclaim_request() override {
        const bool requested=reclaim_pending;reclaim_pending=false;return requested;
    }
    StepResult step(const StepPlan &plan) override {
        if(inject_step_pressure && completions>0) {
            if(!step_pressure_retries) {
                step_before_reclaim=payloads.size();assert(step_before_reclaim>0);
                ++step_pressure_retries;
            }
            if(payloads.size()>=step_before_reclaim) {
                reclaim_pending=true;
                StepResult waiting;
                waiting.resource_wait=ResourceWait::memory_capacity;
                waiting.required_history=150268;
                for(const auto &row:plan.prefills){PrefillOutput out;out.slot=row.slot;waiting.prefills.push_back(out);}
                for(const auto &row:plan.decode){DecodeOutput out;out.slot=row.slot;out.deferred=true;waiting.decode.push_back(out);}
                return waiting;
            }
            step_reclamation_verified=true;inject_step_pressure=false;
        }
        return CompletionFixture::step(plan);
    }
    AdmitResult admit_with_prefix(uint64_t id,const std::vector<int32_t>&prompt,
            const SamplerCfg &sampler,const PrefixStorePlan &plan) override {
        if(inject_capacity_retry&&completions>0&&capacity_retries==0) {
            before_reclaim=payloads.size();assert(before_reclaim>0);
            ++capacity_retries;reclaim_pending=true;
            AdmitResult result;result.status=AdmitResult::Status::busy;return result;
        }
        if(capacity_retries&&!reclamation_verified) {
            assert(payloads.size()<before_reclaim);reclamation_verified=true;
        }
        return CompletionFixture::admit_with_prefix(id,prompt,sampler,plan);
    }
    SeqEngine *seq_engine() override {return this;}
    bool prefix_store_disk_transport() const override {return true;}
    bool snapshot_host_export_supported() const override {return true;}
    GenerateResult generate_impl(const GenerateRequest &,const DaemonIO &) override {std::abort();}
    GenerateResult restore_and_generate_impl(int,const GenerateRequest &,const DaemonIO &) override {std::abort();}
    bool handle_compress(const std::string &,const DaemonIO &) override {return false;}
    void print_ready_banner() const override {}
    bool park(ParkTarget) override {return true;}
    bool unpark(ParkTarget) override {return true;}
    bool is_target_parked() const override {return false;}
    bool snapshot_save(int) override {return false;}
    void snapshot_free(int slot) override {payloads.erase(uint64_t(slot)+1);}
    bool snapshot_used(int slot) const override {return payloads.count(uint64_t(slot)+1);}
    int snapshot_cur_pos(int slot) const override {
        const auto found=payloads.find(uint64_t(slot)+1);
        return found==payloads.end()?0:int(found->second.size());
    }
    static OwnedSnapshot pack(const std::vector<int32_t> &ids) {
        auto *ctx=ggml_init({16384,nullptr,true});assert(ctx);
        auto *tensor=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,1,int64_t(ids.size()));
        ggml_set_name(tensor,"native.fixture.tokens");
        auto *buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buffer);
        ggml_backend_tensor_set(tensor,ids.data(),0,ids.size()*sizeof(int32_t));
        return {ctx,buffer,int(ids.size()),-1};
    }
    OwnedSnapshot snapshot_copy_to_host(int slot) override {
        const auto found=payloads.find(uint64_t(slot)+1);
        if(found==payloads.end())return {};
        ++exported;return pack(found->second);
    }
    ggml_context *snapshot_layout_context(int slot) override {
        layout=snapshot_copy_to_host(slot);return layout.ctx();
    }
    bool snapshot_adopt(int slot,ggml_context *ctx,ggml_backend_buffer_t buffer,int pos,int32_t last) override {
        OwnedSnapshot incoming(ctx,buffer,pos,last);
        auto *tensor=ggml_get_tensor(ctx,"native.fixture.tokens");assert(tensor&&tensor->ne[1]==pos);
        std::vector<int32_t> ids(size_t(pos),0);
        ggml_backend_tensor_get(tensor,ids.data(),0,ids.size()*sizeof(int32_t));
        payloads[uint64_t(slot)+1]=std::move(ids);++imported;return true;
    }
    PrefixStoreEvent save(int slot,PrefixCaptureTicket ticket) override {
        const auto found=payloads.find(ticket.checkpoint.id);
        if(found!=payloads.end())displaced[int(ticket.checkpoint.id)-1]=found->second;
        return CompletionFixture::save(slot,ticket);
    }
    OwnedSnapshot snapshot_take_displaced(int slot) override {
        const auto found=displaced.find(slot);if(found==displaced.end())return {};
        auto out=pack(found->second);displaced.erase(found);++displaced_exports;return out;
    }
    void snapshot_discard_displaced(int slot) override {displaced.erase(slot);}
    void free_drafter() override {}
    void shutdown() override {}
};
int connect_to(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    if (connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
        close(fd);
        return -1;
    }
    timeval timeout{5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    return fd;
}
int unused_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0);
    socklen_t size = sizeof(address);
    assert(getsockname(fd, reinterpret_cast<sockaddr *>(&address), &size) == 0);
    const int port = ntohs(address.sin_port);
    close(fd);
    return port;
}
std::string request(int port, const std::string & text) {
    const int fd = connect_to(port);
    assert(fd >= 0);
    assert(send(fd, text.data(), text.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(text.size()));
    shutdown(fd, SHUT_WR); // A normal HTTP half-close must keep the response readable.
    std::string response;
    char bytes[4096];
    for (;;) {
        const auto count = recv(fd, bytes, sizeof(bytes), 0);
        assert(count >= 0);
        if (!count) break;
        response.append(bytes, static_cast<size_t>(count));
    }
    close(fd);
    return response;
}
void contains(const std::string & text, const std::string & expected) {
    if (text.find(expected) == std::string::npos) {
        std::fprintf(stderr, "Expected %s in response:\n%s\n", expected.c_str(), text.c_str());
        std::abort();
    }
}
}

// Exercise the production asynchronous writer, restart scanner and checksum
// failure path with real GGML host storage and an isolated temporary directory.
void disk_lifecycle() {
    char directory[] = "/tmp/ds41-disk-lifecycle-XXXXXX";
    assert(mkdtemp(directory));
    struct Cleanup {
        const char * path;
        ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{directory};
    test::FakeServingBackend backend;
    DiskCacheConfig config;
    config.cache_dir = directory;
    config.min_tokens = 1;
    config.budget_bytes = 1 << 20;
    config.free_space_reserve_bytes = 0;
    auto snapshot = [] {
        ggml_init_params params{};
        params.mem_size = 16384;
        params.no_alloc = true;
        auto * ctx = ggml_init(params);
        assert(ctx);
        auto * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_set_name(tensor, "fixture.kv");
        auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        assert(buffer);
        const float values[] = {1, 2, 3, 4};
        ggml_backend_tensor_set(tensor, values, 0, sizeof(values));
        return OwnedSnapshot(ctx, buffer, 3, 17);
    };
    const std::vector<int32_t> key{1,2,3};
    {
        DiskPrefixCache cache(config, backend);
        assert(cache.init());
        assert(cache.save_async(snapshot(), key, "fixture auxiliary"));
        cache.drain();
        auto restored = cache.load(key);
        assert(!restored.empty());
        assert(restored.cur_pos() == 3);
        assert(restored.last_tok() == 17);
        float values[4]{};
        ggml_backend_tensor_get(ggml_get_first_tensor(restored.ctx()), values, 0, sizeof(values));
        assert(values[0] == 1 && values[3] == 4);
        assert(cache.load({9,9,9}).empty());
        // The destructor must also drain a pending write, without an explicit
        // drain call or external waiter releasing its payload.
        assert(cache.save_async(snapshot(), {3,2,1}));
    }
    {
        DiskPrefixCache cache(config, backend);
        assert(cache.init());
        assert(!cache.load(key).empty());
        assert(!cache.load({3,2,1}).empty());
    }
    // Corrupt every persisted payload after a successful restart. The next
    // reader must report misses and retire the files rather than adopt data.
    for (const auto & entry : std::filesystem::recursive_directory_iterator(directory)) {
        if (entry.path().extension() != ".dkv") continue;
        std::fstream file(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
        assert(file.is_open());
        file.seekg(-1, std::ios::end);
        char byte = 0;
        file.get(byte);
        file.seekp(-1, std::ios::end);
        file.put(static_cast<char>(static_cast<unsigned char>(byte) ^ 0xff));
        assert(file.good());
    }
    {
        DiskPrefixCache cache(config, backend);
        assert(cache.init());
        assert(cache.load(key).empty());
        assert(cache.load({3,2,1}).empty());
    }
}

void disk_capacity_retry_http(Tokenizer &tokenizer) {
    char directory[]="/tmp/ds41-disk-retry-XXXXXX";
    assert(mkdtemp(directory));
    auto backend=std::make_unique<DiskRetryBackend>();
    auto *observer=backend.get();
    DiskRetryFixture fixture(*observer);observer->engine=&fixture;
    {
        DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
        config.budget_bytes=1u<<20;config.free_space_reserve_bytes=0;
        DiskPrefixCache cache(config,*observer);assert(cache.init());
        ggml_init_params params{16384,nullptr,true};auto *ctx=ggml_init(params);assert(ctx);
        auto *tensor=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,4);ggml_set_name(tensor,"fixture.kv");
        auto *buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buf);
        const float data[]{1,2,3,4};ggml_backend_tensor_set(tensor,data,0,sizeof(data));
        assert(cache.save_async(OwnedSnapshot(ctx,buf,3,2),{0,1,2}));cache.drain();
    }
    {
        luce::engine::LuceEngine engine(std::move(backend));
        ServerConfig config;config.host="127.0.0.1";config.port=unused_port();config.model_name="fixture";
        config.max_ctx=1024;config.prefix_cache_cap=2;config.concurrent_prefix_cache=true;
        config.chat_template_src="{{ messages[0]['content'] }}";
        config.disk_cache_dir=directory;config.disk_cache_min_tokens=1;
        config.disk_cache_policy.mode=DiskPrefixCacheMode::Full;
        HttpServer server(engine,tokenizer,config);
        std::thread listener([&]{assert(server.run()==0);});
        bool ready=false;
        for(int i=0;i<500;++i) {int fd=connect_to(config.port);if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
        assert(ready);
        const std::string body=R"({"model":"fixture","messages":[{"role":"user","content":"abca"}],"max_tokens":1,"stream":false})";
        contains(request(config.port,"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+
            std::to_string(body.size())+"\r\n\r\n"+body),"200 OK");
        assert(fixture.attempts==2&&fixture.restores==1);
        assert(observer->adoptions==1&&observer->frees==1&&observer->staged.empty());
        assert(observer->adoption_attempts==2);
        server.request_stop();listener.join();
    }
    std::filesystem::remove_all(directory);
}

void disk_admission_fairness_http(Tokenizer &tokenizer) {
    auto wire=[](const std::string &prompt) {
        json body{{"model","fixture"},{"messages",json::array({{{"role","user"},{"content",prompt}}})},
                  {"max_tokens",1},{"temperature",0},{"stream",false}};
        const auto text=body.dump();
        return "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+std::to_string(text.size())+"\r\n\r\n"+text;
    };
    auto await=[](const auto &predicate) {
        const auto deadline=std::chrono::steady_clock::now()+2s;
        while(!predicate() && std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(1ms);
        assert(predicate());
    };
    // Natural completion, cancellation after adoption, shutdown during read,
    // and shutdown of an engine-pending admission with a stable request ID.
    for(int scenario=0;scenario<4;++scenario) {
        char directory[]="/tmp/ds41-disk-fairness-XXXXXX";assert(mkdtemp(directory));
        auto backend=std::make_unique<FairDiskBackend>();auto *observer=backend.get();
        FairDiskFixture fixture(*observer);observer->engine=&fixture;
        {
            DiskCacheConfig config;config.cache_dir=directory;config.min_tokens=1;
            config.budget_bytes=1u<<20;config.free_space_reserve_bytes=0;
            DiskPrefixCache cache(config,*observer);assert(cache.init());
            auto *ctx=ggml_init({16384,nullptr,true});assert(ctx);
            auto *tensor=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,4);ggml_set_name(tensor,"fixture.kv");
            auto *buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());assert(buf);
            const float data[]{1,2,3,4};ggml_backend_tensor_set(tensor,data,0,sizeof(data));
            assert(cache.save_async(OwnedSnapshot(ctx,buf,3,2),{0,1,2}));cache.drain();
        }
        observer->reader_allocations=0;observer->block_reader=true;
        {
            luce::engine::LuceEngine engine(std::move(backend));
            ServerConfig config;config.host="127.0.0.1";config.port=unused_port();config.model_name="fixture";
            config.max_ctx=1024;config.prefix_cache_cap=4;config.concurrent_prefix_cache=true;
            config.chat_template_src="{{ messages[0]['content'] }}";
            config.disk_cache_dir=directory;config.disk_cache_min_tokens=1;
            config.disk_cache_policy.mode=DiskPrefixCacheMode::Full;
            HttpServer server(engine,tokenizer,config);
            std::thread listener([&]{assert(server.run()==0);});
            await([&]{const int fd=connect_to(config.port);if(fd<0)return false;close(fd);return true;});
            std::future<std::string> disk_response;
            int cancelled_fd=-1;
            if(scenario==1) {
                cancelled_fd=connect_to(config.port);assert(cancelled_fd>=0);
                const auto text=wire("abca");
                assert(send(cancelled_fd,text.data(),text.size(),MSG_NOSIGNAL)==ssize_t(text.size()));
                shutdown(cancelled_fd,SHUT_WR);
            } else disk_response=std::async(std::launch::async,[&]{return request(config.port,wire("abca"));});
            {
                std::unique_lock<std::mutex> lock(observer->gate_mutex);
                assert(observer->gate.wait_for(lock,2s,[&]{return observer->reader_entered.load();}));
            }
            auto cold=std::async(std::launch::async,[&]{return request(config.port,wire("bcbc"));});
            // This deadline is an ordering assertion, not a sleep to let a
            // racing request get lucky: A's reader is still held by the gate.
            assert(cold.wait_for(2s)==std::future_status::ready);
            contains(cold.get(),"200 OK");assert(fixture.cold_admissions==1);
            assert(observer->reader_allocations==1 && observer->adoptions==0);
            if(scenario==2) {
                server.request_stop();observer->unblock_reader();listener.join();
                assert(disk_response.wait_for(2s)==std::future_status::ready);
                contains(disk_response.get(),"503 Service Unavailable");
                assert(observer->adoptions==0 && observer->frees==0);
                assert(fixture.cancellations==0); // Reader never reached engine admission.
            } else {
                observer->unblock_reader();
                await([&]{return fixture.busy_attempts.load()>0;});
                assert(observer->adoptions==1 && observer->frees==0);
                // Another cold request must not discard A's already adopted
                // checkpoint, and cannot trigger a second NVMe read for A.
                contains(request(config.port,wire("ccbc")),"200 OK");
                assert(observer->adoptions==1 && observer->frees==0 && observer->reader_allocations==1);
                assert(fixture.cancellations==0); // Admitted cold requests are not pending.
                await([&]{return fixture.busy_attempts.load()>=2;});
                if(scenario==1) {
                    linger reset{1,0};setsockopt(cancelled_fd,SOL_SOCKET,SO_LINGER,&reset,sizeof(reset));
                    close(cancelled_fd);await([&]{return observer->frees.load()==1;});
                    assert(fixture.restores==0);
                    await([&]{return fixture.cancellations.load()==1;});
                    assert(fixture.cancelled_id==fixture.disk_admission_id);
                } else if(scenario==3) {
                    server.request_stop();listener.join();
                    assert(disk_response.wait_for(2s)==std::future_status::ready);
                    contains(disk_response.get(),"503 Service Unavailable");
                    assert(fixture.cancellations==1 && fixture.cancelled_id==fixture.disk_admission_id);
                    assert(observer->frees==1 && fixture.restores==0);
                } else {
                    fixture.hold_disk_admission=false;
                    assert(disk_response.wait_for(2s)==std::future_status::ready);
                    contains(disk_response.get(),"200 OK");assert(fixture.restores==1);
                    assert(observer->frees==1 && observer->reader_allocations==1);
                    assert(fixture.cancellations==0);
                }
                if(scenario!=3){server.request_stop();listener.join();}
            }
        }
        std::filesystem::remove_all(directory);
    }
    puts("PASS unrelated admission bypasses blocked disk reader; stable pending IDs, exact cancellation and checkpoint ownership");
}

void workspace_step_reclaim_http(Tokenizer &tokenizer) {
    char directory[]="/tmp/ds41-workspace-step-XXXXXX";assert(mkdtemp(directory));
    {
        auto backend=std::make_unique<NativeTransportFixture>();auto *observer=backend.get();
        observer->inject_step_pressure=true;
        luce::engine::LuceEngine engine(std::move(backend));
        ServerConfig config;config.host="127.0.0.1";config.port=unused_port();config.model_name="fixture";
        config.max_ctx=1024;config.prefix_cache_cap=4;config.concurrent_prefix_cache=true;
        config.chat_template_src="{{ messages[0]['content'] }}";
        config.disk_cache_dir=directory;config.disk_cache_min_tokens=1;
        config.disk_cache_policy.mode=DiskPrefixCacheMode::Full;
        HttpServer server(engine,tokenizer,config);
        std::thread listener([&]{assert(server.run()==0);});
        bool ready=false;
        for(int i=0;i<500;++i){int fd=connect_to(config.port);if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
        assert(ready);
        for(const char *prompt:{"abca","bcab"}) {
            json body{{"model","fixture"},{"messages",json::array({{{"role","user"},{"content",prompt}}})},
                      {"max_tokens",4},{"temperature",0},{"stream",false}};
            const auto text=body.dump();
            contains(request(config.port,"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+
                std::to_string(text.size())+"\r\n\r\n"+text),"200 OK");
        }
        assert(observer->completions==2 && observer->step_pressure_retries==1 && observer->step_reclamation_verified);
        contains(request(config.port,"GET /metrics HTTP/1.1\r\n\r\n"),"\"backpressure_waits\":0");
        server.request_stop();listener.join();
    }
    std::filesystem::remove_all(directory);
    puts("PASS post-step workspace pressure spills optional checkpoints and retries without admission failure");
}

void native_completion_disk_roundtrip(Tokenizer &tokenizer) {
    char directory[]="/tmp/ds41-native-completion-XXXXXX";assert(mkdtemp(directory));
    auto wire=[](const std::string &prompt) {
        json body{{"model","fixture"},{"messages",json::array({{{"role","user"},{"content",prompt}}})},
                  {"max_tokens",4},{"temperature",0},{"stream",false}};
        const auto text=body.dump();
        return "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+std::to_string(text.size())+"\r\n\r\n"+text;
    };
    // More independent conversations than RAM cache slots forces completed
    // checkpoints to spill. Restart then extends the first completed prefix.
    for(int epoch=0;epoch<2;++epoch) {
        auto backend=std::make_unique<NativeTransportFixture>();auto *observer=backend.get();
        observer->inject_capacity_retry=epoch==0;
        luce::engine::LuceEngine engine(std::move(backend));
        ServerConfig config;config.host="127.0.0.1";config.port=unused_port();config.model_name="fixture";
        config.max_ctx=1024;config.prefix_cache_cap=2;config.concurrent_prefix_cache=true;
        config.chat_template_src="{{ messages[0]['content'] }}";
        config.disk_cache_dir=directory;config.disk_cache_min_tokens=1;
        config.disk_cache_policy.mode=DiskPrefixCacheMode::Full;
        config.disk_cache_ttl_hours=8;
        HttpServer server(engine,tokenizer,config);
        std::thread listener([&]{assert(server.run()==0);});
        bool ready=false;
        for(int i=0;i<500;++i) {int fd=connect_to(config.port);if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
        assert(ready);
        if(epoch==0) {
            for(auto prompt:{"abca","bcab","cabc","babc","ccba"})
                contains(request(config.port,wire(prompt)),"200 OK");
            assert(observer->completions==5&&observer->displaced_exports>0);
            assert(observer->capacity_retries==1&&observer->reclamation_verified);
            observer->host_pressure=true;
            bool emptied=false;
            for(int tries=0;tries<100;++tries) {
                const auto props=request(config.port,"GET /props HTTP/1.1\r\n\r\n");
                const auto body_start=props.find("\r\n\r\n");assert(body_start!=std::string::npos);
                if(json::parse(props.substr(body_start+4))["prefix_cache"]["in_use"]==0) {emptied=true;break;}
                std::this_thread::sleep_for(10ms);
            }
            assert(emptied);observer->host_pressure=false;
            const auto metrics=request(config.port,"GET /metrics HTTP/1.1\r\n\r\n");
            contains(metrics,"\"disk_prefix_cache\":{");contains(metrics,"\"ttl_hours\":8.0");
            contains(metrics,"\"backpressure_waits\":0");
        } else {
            const auto response=request(config.port,wire("abcaaaab"));
            contains(response,"200 OK");contains(response,"\"cached_tokens\":7");
            assert(observer->imported==1&&observer->restores==1&&observer->prefilled_rows==1);
            contains(request(config.port,"GET /metrics HTTP/1.1\r\n\r\n"),"\"loads\":1");
            assert(observer->completions==1); // Disk transport must retain this path.
        }
        server.request_stop();listener.join();
        assert(observer->displaced.empty());
    }
    std::filesystem::remove_all(directory);
}

void idle_ram_ttl_http(Tokenizer &tokenizer) {
    CompletionFixture fixture;
    auto backend=std::make_unique<test::FakeServingBackend>();backend->concurrent_engine=&fixture;
    luce::engine::LuceEngine engine(std::move(backend));
    ServerConfig config;config.host="127.0.0.1";config.port=unused_port();config.model_name="fixture";
    config.max_ctx=1024;config.prefix_cache_cap=2;config.concurrent_prefix_cache=true;
    config.chat_template_src="{{ messages[0]['content'] }}";config.disk_cache_ttl_hours=8;
    std::atomic<int64_t> seconds{100*3600};
    HttpServer server(engine,tokenizer,config);
    HttpServerTestAccess::set_inline_clock(server,[&] {
        return std::chrono::steady_clock::time_point{std::chrono::seconds(seconds.load())};
    });
    std::thread listener([&]{assert(server.run()==0);});
    bool ready=false;
    for(int i=0;i<500;++i) {int fd=connect_to(config.port);if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
    assert(ready);
    const std::string body=R"({"model":"fixture","messages":[{"role":"user","content":"abca"}],"max_tokens":4,"stream":false})";
    contains(request(config.port,"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+
        std::to_string(body.size())+"\r\n\r\n"+body),"200 OK");
    assert(fixture.completions==1);
    seconds+=8*3600;
    bool expired=false;
    for(int i=0;i<100;++i) {
        const auto props=request(config.port,"GET /props HTTP/1.1\r\n\r\n");
        const auto doc=json::parse(props.substr(props.find("\r\n\r\n")+4));
        assert(doc["prefix_cache"]["ttl_hours"]==8);
        if(doc["prefix_cache"]["in_use"]==0){expired=true;break;}
        std::this_thread::sleep_for(10ms);
    }
    assert(expired);server.request_stop();listener.join();
    assert(fixture.payloads.empty()); // Policy expiry really released engine payloads.
}

// Exercise actual HTTP serialization with only the numerical backend replaced.
// Pi must receive an incomplete response on a cap, in both transport modes.
void responses_truncation_http(Tokenizer &tokenizer) {
    auto backend=std::make_unique<test::FakeServingBackend>();
    auto *fake=backend.get();
    luce::engine::LuceEngine engine(std::move(backend));
    ServerConfig config; config.host="127.0.0.1";config.port=unused_port();
    config.model_name="fixture";config.max_ctx=1024;config.prefix_cache_cap=0;
    HttpServer server(engine,tokenizer,config);
    std::thread listener([&]{server.run();});
    bool ready=false;
    for(int i=0;i<500;++i){int fd=connect_to(config.port);
        if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
    assert(ready);
    for(const auto *path:{"/v1/models","/v1/models?client_version=1"}) {
        auto wire=request(config.port,std::string("GET ")+path+" HTTP/1.1\r\n\r\n");
        assert(wire.find("ds41-fast-1bit")==std::string::npos);
        fake->advertise_fast_profiles=true;
        wire=request(config.port,std::string("GET ")+path+" HTTP/1.1\r\n\r\n");
        contains(wire,"ds41-fast-1bit");contains(wire,"ds41-fast-2bit");
        fake->advertise_fast_profiles=false;
    }
    // An unavailable precision profile must never silently run the full model.
    for (const auto *path : {"/v1/responses","/v1/chat/completions","/v1/messages"})
        for (const auto *model : {"ds41-fast-1bit","ds41-fast-2bit","ds41-fast-typo"}) {
            json body={{"model",model},{"input","abc"},
                {"messages",json::array({{{"role","user"},{"content","abc"}}})},
                {"max_tokens",2},{"stream",false}};
            const auto payload=body.dump();
            const auto wire=request(config.port,std::string("POST ")+path+
                " HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: "+
                std::to_string(payload.size())+"\r\n\r\n"+payload);
            contains(wire,"404 Not Found");
            assert(!fake->entered.load());
        }
    for(bool streaming:{false,true})for(bool eos:{false,true})for(int cap:{1,2})for(bool stopped:{false,true}) {
        fake->emitted_token=eos?tokenizer.eos_id():0;
        json body={{"model","fixture"},{"input","abc"},{"max_output_tokens",cap},
                   {"stream",streaming},{"reasoning",{{"effort","none"}}}};
        if(stopped)body["stop"]=json::array({"a"});
        auto payload=body.dump();
        auto wire=request(config.port,"POST /v1/responses HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: "+
            std::to_string(payload.size())+"\r\n\r\n"+payload);
        contains(wire,"200 OK");
        const bool incomplete=!eos && cap==1 && !stopped;
        json response;
        if(streaming) {
            int terminals=0;size_t position=0;
            while((position=wire.find("data: ",position))!=std::string::npos){
                position+=6;auto end=wire.find('\n',position);auto text=wire.substr(position,end-position);
                auto event=json::parse(text);auto type=event.value("type","");
                if(type=="response.completed"||type=="response.incomplete"){
                    ++terminals;assert(type==(incomplete?"response.incomplete":"response.completed"));
                    response=event.at("response");
                }
            }
            assert(terminals==1);
        } else response=json::parse(wire.substr(wire.find("\r\n\r\n")+4));
        assert(response.at("status")== (incomplete?"incomplete":"completed"));
        if(incomplete)assert(response.at("incomplete_details").at("reason")=="max_output_tokens");
    }
    server.request_stop();listener.join();
}

// Inspect the real terminal serializer for every API shape, including a true
// speculative run that accepted no proposals and an autoregressive fallback.
void streaming_execution_metadata() {
    for (auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        for (const auto & execution : {std::pair<bool, double>{true, .85}, {true, 0.0}, {false, 0.0}}) {
            SseEmitter emitter(format, "fixture-id", "fixture", 7, json::array(), nullptr);
            emitter.emit_start();
            emitter.emit_token("a");
            GenTimings timings;
            timings.spec_decode_ran = execution.first;
            timings.accept_rate = execution.second;
            json usage;
            bool done = false;
            for (const auto & chunk : emitter.emit_finish(1, &timings)) {
                size_t start = 0;
                while ((start = chunk.find("data: ", start)) != std::string::npos) {
                    start += 6;
                    const auto end = chunk.find('\n', start);
                    const auto data = chunk.substr(start, end - start);
                    if (data == "[DONE]") { done = true; continue; }
                    const auto event = json::parse(data);
                    if (event.contains("usage")) usage = event["usage"];
                    if (event.value("type", "") == "response.completed") usage = event["response"]["usage"];
                    start = end == std::string::npos ? chunk.size() : end;
                }
            }
            assert(usage["spec_decode_ran"].is_boolean());
            assert(usage["spec_decode_ran"].get<bool>() == execution.first);
            assert(usage["accept_rate"].is_number());
            assert(usage["accept_rate"].get<double>() == execution.second);
            if (format == ApiFormat::OPENAI_CHAT) assert(done);
            assert(emitter.emit_finish(1, &timings).empty());
        }
    }
}

void completion_cache_http_lifecycle(Tokenizer &tokenizer, const ServerConfig &base_config) {
    CompletionFixture completion_fixture;
    auto completion_backend = std::make_unique<test::FakeServingBackend>();
    auto *completion_observer=completion_backend.get();
    completion_backend->concurrent_engine = &completion_fixture;
    luce::engine::LuceEngine completion_engine(std::move(completion_backend));
    auto completion_config = base_config;
    completion_config.port = unused_port();
    completion_config.prefix_cache_cap = 2;
    completion_config.concurrent_prefix_cache = true;
    // Keep this lifecycle test independent of a model's chat delimiters. The
    // second HTTP prompt explicitly extends the first consumed token prefix.
    completion_config.chat_template_src = "{{ messages[0]['content'] }}";
    HttpServer completion_server(completion_engine, tokenizer, completion_config);
    std::thread completion_listener([&] { assert(completion_server.run() == 0); });
    bool ready = false;
    for (int i = 0; i < 500; ++i) {
        const int fd = connect_to(completion_config.port);
        if (fd >= 0) { close(fd); ready = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    assert(ready);
    auto completion_wire = [](const std::string &content, int maximum, bool stream = false,
                              const std::string &stop = "") {
        json body{{"model", "fixture"}, {"messages", json::array({
            {{"role", "user"}, {"content", content}}})}, {"max_tokens", maximum},
            {"temperature", 0}, {"stream", stream}};
        if (!stop.empty()) body["stop"] = json::array({stop});
        const auto text = body.dump();
        return "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
            std::to_string(text.size()) + "\r\n\r\n" + text;
    };
    contains(request(completion_config.port, completion_wire("a", 4)), "200 OK");
    assert(completion_fixture.completions.load() == 1);
    assert(completion_observer->displaced_discards.load()>=1);
    assert(completion_fixture.prefilled_rows.load() == 1);
    assert(completion_fixture.last_completion == std::vector<int32_t>({0, 0, 0, 0}));
    // Prompt(1) + generated(4), less the emitted pending bonus(1), gives4.
    const auto continued = request(completion_config.port, completion_wire("aaaaab", 4));
    contains(continued, "200 OK");
    assert(completion_fixture.restores.load() == 1);
    assert(completion_fixture.prefilled_rows.load() == 3); // only two new rows
    assert(completion_fixture.last_completion.size() == 9);
    assert(completion_fixture.completions.load() == 2);
    const auto metrics_wire=request(completion_config.port,"GET /metrics HTTP/1.1\r\n\r\n");
    const auto metrics=json::parse(metrics_wire.substr(metrics_wire.find("\r\n\r\n")+4));
    const auto &history=metrics.at("server").at("perf_history");
    assert(history.size()==2);
    assert(history[0].at("cache_hit")==false && history[1].at("cache_hit")==true);
    const int before_stop = completion_fixture.completions.load();
    contains(request(completion_config.port, completion_wire("b", 8, false, "aa")), "200 OK");
    assert(completion_fixture.completions.load() == before_stop);
    const int before_cancel = completion_fixture.retirements.load();
    const int decoded_before_cancel = completion_fixture.decoded_rows.load();
    completion_fixture.hold_decode.store(true);
    const int cancelled = connect_to(completion_config.port);
    assert(cancelled >= 0);
    const auto cancel_wire = completion_wire("c", 100, true);
    assert(send(cancelled, cancel_wire.data(), cancel_wire.size(), MSG_NOSIGNAL) == ssize_t(cancel_wire.size()));
    char first_stream_bytes[4096];
    assert(recv(cancelled, first_stream_bytes, sizeof(first_stream_bytes), 0) > 0);
    for (int i = 0; i < 500 && completion_fixture.decoded_rows.load() == decoded_before_cancel; ++i)
        std::this_thread::sleep_for(1ms);
    assert(completion_fixture.decoded_rows.load() > decoded_before_cancel);
    linger cancel_reset{1, 0};
    setsockopt(cancelled, SOL_SOCKET, SO_LINGER, &cancel_reset, sizeof(cancel_reset));
    close(cancelled);
    completion_fixture.hold_decode.store(false);
    for (int i = 0; i < 500 && completion_fixture.retirements.load() == before_cancel; ++i)
        std::this_thread::sleep_for(2ms);
    assert(completion_fixture.retirements.load() == before_cancel + 1);
    assert(completion_fixture.completions.load() == before_stop);
    contains(request(completion_config.port, "GET /health HTTP/1.1\r\n\r\n"), "200 OK");
    completion_server.request_stop();
    completion_listener.join();
    assert(!completion_engine.is_serving());

    std::fprintf(stderr, "PASS HTTP completion-prefix publication/restore; pending excluded; unsafe stop/disconnect skipped\n");
}

// Throw outside engine.step's local boundary while one request owns a slot
// and another already waits in AdmissionRetryQueue. Both clients must finish
// even for allocation and non-standard exceptions.
static void scheduler_failure_http(Tokenizer &tokenizer, ServerConfig config) {
    struct FailingSchedulerFixture final : SeqEngine {
        std::atomic<int> admissions{0}, retries{0}, retirements{0}, cancellations{0};
        std::atomic<int> fault{0};
        mutable std::atomic<bool> failing_plan_entered{false};
        std::atomic<bool> release_failure{false};
        bool active = false;
        int slot_count() const override { return 2; }
        int max_context() const override { return 1024; }
        AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
            AdmitResult result;
            if (active) { ++retries; result.status = AdmitResult::Status::busy; }
            else { active = true; ++admissions; result.status = AdmitResult::Status::admitted; result.slot = 0; }
            return result;
        }
        StepPlanLimits step_plan_limits(int) const override {
            if (fault != 0) {
                failing_plan_entered = true;
                while (!release_failure) std::this_thread::sleep_for(1ms);
                if (fault == 1) throw std::bad_alloc();
                throw 17;
            }
            return {2,64,128,1};
        }
        StepResult step(const StepPlan &plan) override {
            StepResult result;
            for (const auto &row : plan.prefills) {
                PrefillOutput out; out.slot = row.slot; result.prefills.push_back(out);
            }
            std::this_thread::sleep_for(1ms);
            return result;
        }
        void retire(int slot) override {
            if (slot == 0 && active) { active = false; ++retirements; }
        }
        void cancel_pending_admission(uint64_t) override { ++cancellations; }
        bool token_is_eos(int32_t) const override { return false; }
    };
    for (int fault : {1,2}) {
        FailingSchedulerFixture fixture;
        auto backend = std::make_unique<test::FakeServingBackend>();
        backend->concurrent_engine = &fixture;
        luce::engine::LuceEngine engine(std::move(backend));
        config.port = unused_port();
        config.concurrent_prefix_cache = false;
        HttpServer server(engine, tokenizer, config);
        std::thread listener([&] { assert(server.run() == 0); });
        bool ready = false;
        for (int i = 0; i < 500; ++i) {
            const int fd = connect_to(config.port);
            if (fd >= 0) { close(fd); ready = true; break; }
            std::this_thread::sleep_for(2ms);
        }
        assert(ready);
        const std::string body = R"({"model":"fixture","messages":[{"role":"user","content":"a"}],"max_tokens":4,"stream":false})";
        const std::string wire = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        auto first = std::async(std::launch::async, [&] { return request(config.port, wire); });
        for (int i = 0; i < 500 && fixture.admissions == 0; ++i) std::this_thread::sleep_for(2ms);
        assert(fixture.admissions == 1);
        auto waiting = std::async(std::launch::async, [&] { return request(config.port, wire); });
        for (int i = 0; i < 500 && fixture.retries == 0; ++i) std::this_thread::sleep_for(2ms);
        assert(fixture.retries > 0);
        fixture.fault = fault;
        for (int i = 0; i < 500 && !fixture.failing_plan_entered; ++i) std::this_thread::sleep_for(2ms);
        assert(fixture.failing_plan_entered);
        auto queued = std::async(std::launch::async, [&] { return request(config.port, wire); });
        for (int i = 0; i < 500 && !HttpServerTestAccess::has_pending(server); ++i) std::this_thread::sleep_for(2ms);
        assert(HttpServerTestAccess::has_pending(server));
        fixture.release_failure = true;
        assert(first.wait_for(5s) == std::future_status::ready);
        assert(waiting.wait_for(5s) == std::future_status::ready);
        assert(queued.wait_for(5s) == std::future_status::ready);
        for (const auto &response : {first.get(), waiting.get(), queued.get()}) {
            contains(response, "500 Internal Server Error");
            contains(response, "execution_failed");
        }
        server.request_stop();
        listener.join();
        assert(fixture.retirements == 1 && fixture.cancellations == 1);
    }
    std::fprintf(stderr, "PASS scheduler allocation/unknown failure releases live, deferred and raw queued clients\n");
}

static void deepseek_thinking_levels() {
    ServerConfig config;config.arch="deepseek41";
    for(const auto &[effort,budget]:std::vector<std::pair<std::string,int>>{{"low",50},{"high",75},{"max",100},{"1",1},{"37",37},{"100",100}}) {
        for(bool nested:{false,true}) {
            ParsedRequest req;req.max_output=32768;
            json body=nested?json{{"reasoning",{{"effort",effort}}}}:json{{"reasoning_effort",effort}};
            apply_request_reasoning(body,config,req);
            assert(req.thinking_enabled && req.thinking_opt_in && req.reasoning_effort==effort);
            std::vector<ChatMessage> messages(1);messages[0].role="user";messages[0].content="solve";
            const auto prompt=render_chat_template(messages,ChatFormat::DEEPSEEK41,true,
                req.thinking_enabled,"",req.reasoning_effort);
            assert(prompt.find("Reasoning Effort: "+std::to_string(budget))!=std::string::npos);
        }
    }
    ParsedRequest off;off.max_output=32768;
    apply_request_reasoning(json{{"reasoning",{{"effort","none"}}}},config,off);
    assert(!off.thinking_enabled && !off.thinking_opt_in);
    ParsedRequest enabled;enabled.max_output=32768;
    apply_request_reasoning(json{{"thinking",{{"type","enabled"},{"budget_tokens",256}}}},config,enabled);
    assert(enabled.thinking_enabled && enabled.reasoning_effort=="high" && enabled.per_req_phase1_cap==256);
    for (const json &bad : std::vector<json>{
        {{"reasoning_effort","typo"}},{{"reasoning_effort","0"}},{{"reasoning_effort","101"}},
        {{"reasoning_effort",true}},{{"reasoning","high"}},
        {{"thinking",{{"type","typo"}}}},{{"thinking",{{"budget_tokens",-1}}}},
        {{"thinking",{{"budget_tokens",4294967296ull}}}},{{"thinking",{{"reply_budget","bad"}}}}}) {
        bool rejected=false;try {ParsedRequest req;req.max_output=32768;apply_request_reasoning(bad,config,req);}
        catch(const std::exception &) {rejected=true;} assert(rejected);
    }
    for(const json &body:std::vector<json>{{{"reasoning_effort",nullptr}},{{"reasoning",nullptr}},{{"thinking",nullptr}}}) {
        ParsedRequest req;req.max_output=32768;apply_request_reasoning(body,config,req);
        assert(!req.thinking_enabled);
    }
    for(bool value:{false,true}) {ParsedRequest req;req.max_output=32768;
        apply_request_reasoning(json{{"thinking",value}},config,req);
        assert(req.thinking_enabled==value && req.thinking_opt_in==value);}
    std::fprintf(stderr,"PASS DS41 low/high/max reasoning resolution and model-facing numeric prompt budgets; none and explicit thinking budget\n");
}

int main() {
    deepseek_thinking_levels();
    streaming_execution_metadata();
    disk_lifecycle();
    auto backend = std::make_unique<test::FakeServingBackend>();
    auto * observer = backend.get();
    observer->live_cache = true;
    luce::engine::LuceEngine engine(std::move(backend));
    Tokenizer tokenizer;
    // A tiny vocabulary exercises real token rendering without a model file.
    char vocabulary[] = "/tmp/ds41-http-vocabulary-XXXXXX";
    const int vocabulary_fd = mkstemp(vocabulary);
    assert(vocabulary_fd >= 0);
    close(vocabulary_fd);
    auto * metadata = gguf_init_empty();
    const char * words[] = {"a", "b", "c", "<|im_start|>", "<|im_end|>"};
    const int32_t types[] = {1, 1, 1, 3, 3};
    gguf_set_arr_str(metadata, "tokenizer.ggml.tokens", words, 5);
    gguf_set_arr_data(metadata, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 5);
    gguf_set_val_u32(metadata, "tokenizer.ggml.eos_token_id", 4);
    assert(gguf_write_to_file(metadata, vocabulary, true));
    gguf_free(metadata);
    assert(tokenizer.load_from_gguf(vocabulary));
    responses_truncation_http(tokenizer);
    disk_capacity_retry_http(tokenizer);
    disk_admission_fairness_http(tokenizer);
    workspace_step_reclaim_http(tokenizer);
    native_completion_disk_roundtrip(tokenizer);
    idle_ram_ttl_http(tokenizer);
    unlink(vocabulary);
    {
        ServerConfig props_config;
        props_config.arch = "deepseek41";
        PrefixCache props_cache(0, tokenizer);
        ToolMemory props_tools;
        auto props = build_props_body(props_config, props_cache, props_tools);
        assert(props["capabilities"]["speculative_supported"] == true);
        assert(props["speculative_mode"] == "off");
        props_config.speculative_enabled = true;
        props = build_props_body(props_config, props_cache, props_tools);
        assert(props["speculative_mode"] == "mtp");
        assert(props["speculative"]["enabled"] == true);
        assert(props["speculative"]["ddtree_budget"].is_null());
    }
    ServerConfig config;
    config.host = "127.0.0.1";
    config.port = unused_port();
    config.model_name = "fixture";
    config.max_ctx = 1024;
    config.prefix_cache_cap = 1;
    config.agent_turn_cache = true;
    HttpServer server(engine, tokenizer, config);
    int exit_status = -1;
    std::thread listener([&] { exit_status = server.run(); });
    bool ready = false;
    for (int i = 0; i < 500; ++i) {
        const int fd = connect_to(config.port);
        if (fd >= 0) { close(fd); ready = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    assert(ready);
    contains(request(config.port, "GET /health HTTP/1.1\r\nHost: local\r\n\r\n"), "200 OK");
    contains(request(config.port, "GET /metrics HTTP/1.1\r\n\r\n"), "200 OK");
    // Rollback routes exercise the real parser, peer check and owner wakeup.
    const auto rollback_wire = [](const std::string & body) {
        return "POST /admin/experts/rollback HTTP/1.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
    };
    const std::string valid_rollback = R"({"layer":1,"expert":2,"expected_version":7})";
    contains(request(config.port, rollback_wire(valid_rollback)), "501 Not Implemented");
    observer->rollback_enabled = true;
    const auto initial_expert = request(config.port, "GET /admin/experts/1/2 HTTP/1.1\r\n\r\n");
    contains(initial_expert, "\"version\":7");
    contains(initial_expert, "\"rollback_recovery\":null");
    contains(initial_expert, "\"promotion_policy\":{");
    contains(initial_expert, "\"native_load_bytes\":1024");
    contains(initial_expert, "\"error_version\":7");
    contains(initial_expert, "\"score\":7.5");
    observer->rollback_recovery_enabled = true;
    const auto recovered_expert = request(config.port, "GET /admin/experts/1/2 HTTP/1.1\r\n\r\n");
    contains(recovered_expert, "\"discovery_skips\":2");
    contains(recovered_expert, "\"selected_matches_current\":false");
    contains(recovered_expert, "\"committed\":true");
    observer->rollback_recovery_enabled = false;
    contains(request(config.port, rollback_wire(R"({"layer":1,"expert":2,"expected_version":6})")), "409 Conflict");
    contains(request(config.port, rollback_wire(R"({"layer":1,"expert":2,"expected_version":-1})")), "400 Bad Request");
    contains(request(config.port, rollback_wire(R"({"layer":1,"expert":2,"expected_version":18446744073709551616})")), "400 Bad Request");
    contains(request(config.port, rollback_wire(R"({"layer":1.5,"expert":2,"expected_version":7})")), "400 Bad Request");
    contains(request(config.port, rollback_wire(R"({"layer":1,"expert":2,"expected_version":7,"path":"/tmp/x"})")), "400 Bad Request");
    contains(request(config.port, rollback_wire(R"({"layer":1,"expert":9,"expected_version":7})")), "400 Bad Request");
    observer->rollback_failure = 1;
    contains(request(config.port, rollback_wire(valid_rollback)), "429 Too Many Requests");
    observer->rollback_failure = 2;
    contains(request(config.port, rollback_wire(valid_rollback)), "503 Service Unavailable");
    observer->rollback_failure = 0;
    contains(request(config.port, rollback_wire(valid_rollback)), "202 Accepted");
    for (int i = 0; i < 500 && observer->rollback_owner_runs == 0; ++i) std::this_thread::sleep_for(2ms);
    assert(observer->rollback_owner_runs == 1 && !observer->entered);
    contains(request(config.port, "GET /admin/experts/rollback/3 HTTP/1.1\r\n\r\n"), "published");
    contains(request(config.port, "GET /admin/experts/rollback/4 HTTP/1.1\r\n\r\n"), "404 Not Found");
    contains(request(config.port, "GET /admin/experts/rollback/3junk HTTP/1.1\r\n\r\n"), "400 Bad Request");
    // Use an actual nonloopback source address on this host, connecting to
    // the loopback listener. No external network or remote host is required.
    ifaddrs * interfaces = nullptr;
    assert(getifaddrs(&interfaces) == 0);
    bool remote_checked = false;
    for (auto * entry = interfaces; entry && !remote_checked; entry = entry->ifa_next) {
        if (!entry->ifa_addr || entry->ifa_addr->sa_family != AF_INET) continue;
        auto source = *reinterpret_cast<sockaddr_in *>(entry->ifa_addr);
        if ((ntohl(source.sin_addr.s_addr) >> 24) == 127) continue;
        source.sin_port = 0;
        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        assert(fd >= 0 && bind(fd, reinterpret_cast<sockaddr *>(&source), sizeof(source)) == 0);
        sockaddr_in destination{};
        destination.sin_family = AF_INET;
        destination.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        destination.sin_port = htons(config.port);
        assert(connect(fd, reinterpret_cast<sockaddr *>(&destination), sizeof(destination)) == 0);
        const std::string forged = "GET /admin/experts/1/2 HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 127.0.0.1\r\n\r\n";
        assert(send(fd, forged.data(), forged.size(), MSG_NOSIGNAL) == ssize_t(forged.size()));
        shutdown(fd, SHUT_WR);
        std::string response;
        char bytes[1024];
        for (ssize_t count; (count = recv(fd, bytes, sizeof(bytes), 0)) > 0;)
            response.append(bytes, size_t(count));
        contains(response, "403 Forbidden");
        close(fd);
        remote_checked = true;
    }
    freeifaddrs(interfaces);
    if (!remote_checked) std::fprintf(stderr, "SKIP nonloopback TCP peer: no local IPv4 interface\n");
    int admin_pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, admin_pair) == 0);
    std::thread unknown_peer([&] { HttpServerTestAccess::serve(server, admin_pair[1]); });
    const auto forged = std::string("GET /admin/experts/1/2 HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 127.0.0.1\r\n\r\n");
    assert(send(admin_pair[0], forged.data(), forged.size(), MSG_NOSIGNAL) == ssize_t(forged.size()));
    shutdown(admin_pair[0], SHUT_WR);
    std::string denied;
    char admin_bytes[1024];
    for (ssize_t count; (count = recv(admin_pair[0], admin_bytes, sizeof(admin_bytes), 0)) > 0;)
        denied.append(admin_bytes, size_t(count));
    contains(denied, "403 Forbidden");
    close(admin_pair[0]);
    unknown_peer.join();
    observer->rollback_enabled = false;
    for (const auto * fields : {"Content-Length: 1junk\r\n", "Content-Length: -1\r\n",
            "Content-Length: 1\r\nContent-Length: 1\r\n", "Transfer-Encoding: chunked\r\n"}) {
        const auto response = request(config.port, std::string("POST /v1/chat/completions HTTP/1.1\r\n") + fields + "\r\n");
        contains(response, "400 Bad Request");
        contains(response, "invalid_request_error");
    }
    // Type validation remains a client error; it must not reach tokenization
    // or become an internal server error after request-boundary changes.
    const std::string invalid_thinking = R"({"messages":[{"role":"user","content":"abc"}],"chat_template_kwargs":{"enable_thinking":42}})";
    const auto thinking_error = request(config.port,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(invalid_thinking.size()) + "\r\n\r\n" + invalid_thinking);
    contains(thinking_error, "400 Bad Request");
    contains(thinking_error, "enable_thinking must be a boolean");

    // This previously escaped the detached handler and terminated the process.
    observer->invalid_metrics = true;
    contains(request(config.port, "GET /metrics HTTP/1.1\r\n\r\n"), "server_error");
    observer->invalid_metrics = false;
    contains(request(config.port, "GET /health HTTP/1.1\r\n\r\n"), "200 OK");

    observer->spec_decode_ran = true;
    observer->accept_rate = .85;
    const std::string body = R"({"model":"fixture","messages":[{"role":"user","content":"abc"}],"max_tokens":1,"stream":true})";
    const auto completion = request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body);
    contains(completion, "text/event-stream");
    contains(completion, "data: [DONE]");
    contains(completion, "\"content\":\"a\"");
    assert(observer->entered.load());
    contains(completion, "\"spec_decode_ran\":true");
    contains(completion, "\"accept_rate\":0.85");
    observer->spec_decode_ran = false;
    observer->accept_rate = 0;

    assert(observer->deferred_saves.load() == 1);
    assert(observer->snapshot_copies.load() == 0);
    const std::string continued_body = R"({"model":"fixture","messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"a"},{"role":"user","content":"bc"}],"max_tokens":1,"stream":true})";
    const auto continued = request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(continued_body.size()) + "\r\n\r\n" + continued_body);
    contains(continued, "data: [DONE]");
    contains(continued, "\"spec_decode_ran\":false");
    contains(continued, "\"accept_rate\":0.0");
    assert(observer->restores.load() == 1);
    assert(observer->deferred_saves.load() == 2);
    assert(observer->snapshot_copies.load() == 0);

    const std::string unrelated_body = R"({"model":"fixture","messages":[{"role":"user","content":"ccb"}],"max_tokens":1,"stream":true})";
    contains(request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(unrelated_body.size()) + "\r\n\r\n" + unrelated_body), "data: [DONE]");
    assert(observer->restores.load() == 1);
    assert(observer->snapshot_copies.load() == 0);

    // Non-streaming requests must stop during inference, not replay all
    // generated tokens after spending the whole generation budget.
    observer->max_emitted_tokens.store(8);
    const std::string stopped_body = R"({"model":"fixture","messages":[{"role":"user","content":"abc"}],"max_tokens":8,"stream":false,"stop":["a"]})";
    const auto stopped = request(config.port,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(stopped_body.size()) + "\r\n\r\n" + stopped_body);
    contains(stopped, "200 OK");
    contains(stopped, "\"finish_reason\":\"stop\"");
    assert(observer->emitted_tokens.load() == 1);
    observer->max_emitted_tokens.store(1);

    for (int fault : {1, 2}) {
        observer->throw_execution.store(fault);
        const auto failed_stream = request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
        contains(failed_stream, "200 OK"); // SSE headers were already committed.
        contains(failed_stream, "\"code\":\"execution_failed\"");
        contains(failed_stream, "data: [DONE]");
        assert(failed_stream.find("HTTP/1.1 500") == std::string::npos);
        observer->throw_execution.store(fault);
        const std::string nonstream = R"({"model":"fixture","messages":[{"role":"user","content":"abc"}],"max_tokens":1,"stream":false})";
        const auto failed_json = request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
            std::to_string(nonstream.size()) + "\r\n\r\n" + nonstream);
        contains(failed_json, "500 Internal Server Error");
        contains(failed_json, "execution_failed");
        contains(request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body), "data: [DONE]");
    }

    observer->resource_exhausted.store(true);
    const std::string failed_body = R"({"model":"fixture","messages":[{"role":"user","content":"abc"}],"max_tokens":1,"stream":false})";
    const auto unavailable = request(config.port, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(failed_body.size()) + "\r\n\r\n" + failed_body);
    contains(unavailable, "503 Service Unavailable");
    contains(unavailable, "resource_exhausted");
    contains(unavailable, "\"type\":\"server_error\"");
    observer->resource_exhausted.store(false);

    // A disconnected generation must cancel without killing the worker.
    observer->entered.store(false);
    observer->wait_for_cancel.store(true);
    const int disconnected = connect_to(config.port);
    const std::string wire = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    assert(send(disconnected, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size()));
    for (int i = 0; i < 500 && !observer->entered.load(); ++i) std::this_thread::sleep_for(2ms);
    assert(observer->entered.load());
    linger reset{1, 0};
    setsockopt(disconnected, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset));
    close(disconnected);
    for (int i = 0; i < 500 && !observer->cancelled.load(); ++i) std::this_thread::sleep_for(2ms);
    assert(observer->cancelled.load());
    observer->wait_for_cancel.store(false);

    // Shutdown must release a client still reading an incomplete request.
    const int partial = connect_to(config.port);
    const char prefix[] = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{";
    assert(send(partial, prefix, sizeof(prefix)-1, MSG_NOSIGNAL) > 0);
    observer->entered.store(false);
    observer->cancelled.store(false);
    observer->wait_for_cancel.store(true);
    const int in_flight = connect_to(config.port);
    assert(send(in_flight, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size()));
    for (int i = 0; i < 500 && !observer->entered.load(); ++i) std::this_thread::sleep_for(2ms);
    assert(observer->entered.load());
    assert(observer->foreground_count.load() == 1);
    const int queued = connect_to(config.port);
    assert(send(queued, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size()));
    for (int i = 0; i < 500 && !HttpServerTestAccess::has_pending(server); ++i) std::this_thread::sleep_for(2ms);
    assert(HttpServerTestAccess::has_pending(server));
    // The active backend owns one guard; a second queued request owns none.
    assert(observer->foreground_count.load() == 1);
    server.request_stop();
    listener.join();
    assert(observer->cancelled.load());
    assert(observer->foreground_count.load() == 0);
    close(queued);
    close(in_flight);
    close(partial);
    assert(exit_status == 0);
    assert(!engine.is_serving());

    // Admission failures happen before streaming headers; the real concurrent
    // scheduler must complete this request and continue accepting work.
    auto parallel_backend = std::make_unique<test::FakeServingBackend>();
    parallel_backend->concurrent = true;
    luce::engine::LuceEngine parallel_engine(std::move(parallel_backend));
    auto parallel_config = config;
    parallel_config.port = unused_port();
    parallel_config.prefix_cache_cap = 0;
    parallel_config.agent_turn_cache = false;
    HttpServer parallel_server(parallel_engine, tokenizer, parallel_config);
    int parallel_exit = -1;
    std::thread parallel_listener([&] { parallel_exit = parallel_server.run(); });
    ready = false;
    for (int i = 0; i < 500; ++i) {
        const int fd = connect_to(parallel_config.port);
        if (fd >= 0) { close(fd); ready = true; break; }
        std::this_thread::sleep_for(2ms);
    }
    assert(ready);
    const auto failed_admission = request(parallel_config.port,
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body);
    contains(failed_admission, "500 Internal Server Error");
    contains(failed_admission, "execution_failed");
    contains(request(parallel_config.port, "GET /health HTTP/1.1\r\n\r\n"), "200 OK");
    parallel_server.request_stop();
    parallel_listener.join();
    assert(parallel_exit == 0 && !parallel_engine.is_serving());

    ConcurrentFixture concurrent;
    auto working_backend=std::make_unique<test::FakeServingBackend>();
    working_backend->concurrent_engine=&concurrent;
    luce::engine::LuceEngine working_engine(std::move(working_backend));
    parallel_config.port=unused_port();
    HttpServer working_server(working_engine,tokenizer,parallel_config);
    std::thread working_listener([&]{assert(working_server.run()==0);});
    ready=false;
    for(int i=0;i<500;++i){const int fd=connect_to(parallel_config.port);if(fd>=0){close(fd);ready=true;break;}std::this_thread::sleep_for(2ms);}
    assert(ready);
    const std::string concurrent_body=R"({"model":"fixture","messages":[{"role":"user","content":"a"}],"max_tokens":4,"temperature":0})";
    const std::string concurrent_wire="POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+std::to_string(concurrent_body.size())+"\r\n\r\n"+concurrent_body;
    std::string first,second;
    std::thread client_a([&]{first=request(parallel_config.port,concurrent_wire);});
    std::thread client_b([&]{second=request(parallel_config.port,concurrent_wire);});
    client_a.join();client_b.join();
    contains(first,"200 OK");contains(second,"200 OK");
    contains(first,"length");contains(second,"length");
    contains(first,"\"spec_decode_ran\":true");contains(second,"\"spec_decode_ran\":true");
    contains(first,"\"completion_tokens\":4");contains(second,"\"completion_tokens\":4");
    assert(concurrent.q1_retries==1);
    assert(concurrent.admissions==2&&concurrent.retirements==2&&concurrent.batched_steps>0);
    assert(concurrent.pool.active_sequence_count()==0);
    working_server.request_stop();working_listener.join();
    completion_cache_http_lifecycle(tokenizer, parallel_config);
    scheduler_failure_http(tokenizer, parallel_config);
}
