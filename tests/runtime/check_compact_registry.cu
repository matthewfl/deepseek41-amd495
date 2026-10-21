#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/expert_foreground_activity.h"
#include <cassert>
#include <cstdio>
#include "prefill/candidate_restart_fixture.h"
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
#define H(x) do{auto e=(x);if(e!=hipSuccess){fprintf(stderr,"%s\n",hipGetErrorString(e));return 1;}}while(0)
__global__ void observe(const uint64_t *table,const uint8_t *formats,int *out) {
 if(threadIdx.x==0){out[0]=formats[0];for(int j=0;j<3;++j)out[j+1]=*(const uint8_t*)table[j];out[4]=table[3]==0&&table[4]==0&&table[5]==0;}
}
namespace {
// Same real registry construction and publication as the original fixture,
// now fed authenticated quantizer output from a different executed process.
int restarted_publication(const std::filesystem::path &directory) {
    using namespace ds41_fixture;
    const auto original = RestartRecord::read(directory);
    assert(getpid() != original.producer);
    CandidateRestartFixture fixture;
    const auto proposals = quant::discover_candidates(directory, fixture.source, [] { return true; });
    assert(proposals.size() == 1 && proposals[0].id == original.id);
    auto loaded = quant::load_candidate(directory, original.id, proposals[0].provenance,
                                        [] { return true; });
    assert(!loaded.accepted);
    hipStream_t stream;
    H(hipStreamCreate(&stream));
    uint64_t *table = nullptr;
    uint8_t *formats = nullptr;
    H(hipMalloc(&table, 6 * sizeof(uint64_t)));
    H(hipMalloc(&formats, 1));
    std::vector<uintptr_t> baseline(6);
    for (size_t part = 0; part < 3; ++part) {
        void *memory = nullptr;
        H(hipMalloc(&memory, fixture.baseline[part].payload.size()));
        H(hipMemset(memory, 0, fixture.baseline[part].payload.size()));
        baseline[part] = reinterpret_cast<uintptr_t>(memory);
    }
    H(hipMemcpy(table, baseline.data(), baseline.size() * sizeof(uintptr_t), hipMemcpyHostToDevice));
    const uint8_t baseline_format = 16;
    H(hipMemcpy(formats, &baseline_format, 1, hipMemcpyHostToDevice));
    {
        Registry registry(256, 256, 1, 8 << 20,
            [](int, int, auto &) -> std::shared_ptr<Storage> { return {}; }, 0, false, true);
        registry.bind_layer(0, table, formats, baseline);
        registry.before_graph(stream);
        H(hipStreamSynchronize(stream));
        const auto initial = registry.expert_rollback_info(0, 0);
        assert(initial.version == 0 && initial.current_id.empty());
        auto assert_baseline = [&] {
            const auto info = registry.expert_rollback_info(0, 0);
            assert(info.version == initial.version && info.current_id.empty());
            std::array<uint64_t, 6> device{};
            H(hipMemcpy(device.data(), table, sizeof(device), hipMemcpyDeviceToHost));
            assert(std::equal(device.begin(), device.end(), baseline.begin()));
            assert(registry.stats().compact_published == 0);
            return 0;
        };
        assert(assert_baseline() == 0); // authenticated bytes alone changed nothing
        auto state = std::make_shared<maintenance::IdleState>();
        state->generation = uint64_t(getpid());
        const maintenance::IdleLease idle(state, state->generation.load());
        assert(idle.generation() != original.generation);
        auto [current, older] = fixture.cohorts(true);
        auto incomplete = current;
        incomplete.samples.pop_back();
        auto insufficient = quant::revalidate_stored_candidate(directory, proposals[0],
            fixture.source, fixture.official, fixture.baseline, incomplete, older, idle);
        assert(!insufficient && assert_baseline() == 0);
        quant::RestartQuarantine quarantine;
        auto choice = quant::try_restart_proposals(proposals, fixture.source.source_identity,
            quarantine, [&](const quant::StoredCandidate &proposal) {
                return quant::revalidate_stored_candidate(directory, proposal, fixture.source,
                    fixture.official, fixture.baseline, current, older, idle);
            }, [] { assert(false); },
            [](const quant::StoredCandidate &, const std::exception &) { assert(false); });
        assert(choice.candidate && choice.candidate->accepted && choice.id == original.id);
        assert(choice.candidate->calibration_hash == original.calibration);
        assert(choice.candidate->current_hash != original.current);
        assert(choice.candidate->older_hash != original.older);
        std::array<size_t, 3> bytes{};
        for (size_t part = 0; part < 3; ++part) bytes[part] = choice.candidate->weights[part].payload.size();
        auto storage = Storage::allocate_and_fill(registry.candidate_budget(), bytes,
            [&](size_t part, void *destination, size_t count) {
                std::memcpy(destination, choice.candidate->weights[part].payload.data(), count);
            });
        assert(registry.submit_compact_candidate(0, 0, storage, initial.version, choice.id));
        storage.reset();
        assert(assert_baseline() == 0); // queued work is not owner publication
        registry.before_graph(stream);
        H(hipStreamSynchronize(stream));
        const auto installed = registry.expert_rollback_info(0, 0);
        const auto resident = registry.incumbent_snapshot(0, 0);
        assert(installed.version == initial.version + 1 && installed.current_id == original.id);
        assert(resident.owner && resident.version == installed.version);
        assert(registry.stats().compact_published == 1);
        for (size_t part = 0; part < 3; ++part) {
            std::vector<uint8_t> actual(bytes[part]);
            H(hipMemcpy(actual.data(), reinterpret_cast<const void *>(resident.pointers[part]),
                        actual.size(), hipMemcpyDeviceToHost));
            assert(std::equal(actual.begin(), actual.end(), choice.candidate->weights[part].payload.begin()));
        }
        std::printf("PASS exec restart native owner pid=%d producer=%d artifact=%s "
                    "owner_version=%llu->%llu fresh_validation_epoch=%llu\n",
                    int(getpid()), int(original.producer), original.id.c_str(),
                    static_cast<unsigned long long>(initial.version),
                    static_cast<unsigned long long>(installed.version),
                    static_cast<unsigned long long>(idle.generation()));
    }
    for (size_t part = 0; part < 3; ++part) H(hipFree(reinterpret_cast<void *>(baseline[part])));
    H(hipFree(table));
    H(hipFree(formats));
    H(hipStreamDestroy(stream));
    return 0;
}
void restart_child(const std::filesystem::path &executable, const char *mode,
                   const std::filesystem::path &directory) {
    std::string exe = executable.string(), path = directory.string();
    char *arguments[]{exe.data(), const_cast<char *>(mode), path.data(), nullptr};
    pid_t child = 0;
    assert(posix_spawn(&child, exe.c_str(), nullptr, nullptr, arguments, environ) == 0);
    int status = 0;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
} // namespace
int main(int argc, char **argv) {
    if (argc == 3) {
        if (std::string(argv[1]) == "produce") {
            ds41_fixture::produce_restart_candidate(argv[2]);
            return 0;
        }
        assert(std::string(argv[1]) == "restart");
        return restarted_publication(argv[2]);
    }
    assert(argc == 1);
    const auto executable = std::filesystem::canonical("/proc/self/exe");
    const auto directory = std::filesystem::temp_directory_path() /
        ("ds41-native-restart-" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    restart_child(executable, "produce", directory);
    restart_child(executable, "restart", directory);
    std::filesystem::remove_all(directory);
    hipStream_t stream;H(hipStreamCreate(&stream));uint64_t*table;uint8_t*formats;int*out;H(hipMalloc(&table,48));H(hipMalloc(&formats,1));H(hipMalloc(&out,20));std::vector<uint64_t> baseline(6);std::vector<void*> owners;
 for(int j=0;j<3;++j){void*p;H(hipMalloc(&p,65536));H(hipMemset(p,1,65536));baseline[j]=(uintptr_t)p;owners.push_back(p);}H(hipMemcpy(table,baseline.data(),48,hipMemcpyHostToDevice));H(hipMemset(formats,16,1));
 {Registry registry(256,256,1,8<<20,[](int,int,auto&budget)->std::shared_ptr<Storage>{return Storage::allocate_and_fill(budget,std::array<size_t,6>{32768,32768,32768,2048,2048,2048},[](size_t j,void*p,size_t n){memset(p,j<3?44:127,n);});},0,false,true);registry.bind_layer(0,table,formats,baseline);uint64_t*prefill;H(hipMalloc(&prefill,24));H(hipMemcpy(prefill,baseline.data(),24,hipMemcpyHostToDevice));uint64_t prefill_epoch=0;
 registry.bind_prefill_publication(0,[&](void*device,uint64_t epoch,hipStream_t stream){assert(epoch==prefill_epoch++);return hipMemcpyAsync(prefill,device,24,hipMemcpyDeviceToDevice,stream)==hipSuccess;});registry.before_graph(stream);
 std::array<size_t,3> sizes{256*256*66/256,256*256*66/256,256*256*84/256};auto storage=Storage::allocate_and_fill(registry.candidate_budget(),sizes,[](size_t j,void*p,size_t n){memset(p,20+j,n);});assert(registry.submit_compact_candidate(0,0,storage));storage.reset();registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));int values[5];H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[0]==16&&values[1]==20&&values[2]==21&&values[3]==22&&values[4]==1);assert(registry.maintenance_snapshot().owner_valid);assert(registry.maintenance_snapshot().owner.compact_published==1);assert(registry.stats().compact_published==1);
 auto incumbent=registry.incumbent_snapshot(0,0);assert(incumbent.owner&&incumbent.version==1);
 auto replacement=Storage::allocate_and_fill(registry.candidate_budget(),sizes,[](size_t j,void*p,size_t n){memset(p,30+j,n);});assert(registry.submit_compact_candidate(0,0,replacement,incumbent.version));replacement.reset();{luce::deepseek4::maintenance::ForegroundActivity foreground(registry.maintenance_state(), [] {});assert(registry.pump_owner_idle(stream));}observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[1]==30&&values[2]==31&&values[3]==32);assert(registry.maintenance_snapshot().owner.compact_published==2);assert(registry.stats().compact_published==2);
 auto stale=Storage::allocate_and_fill(registry.candidate_budget(),sizes,[](size_t j,void*p,size_t n){memset(p,40+j,n);});assert(registry.submit_compact_candidate(0,0,stale,incumbent.version));stale.reset();registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[1]==30&&registry.stats().compact_published==2);
 registry.request_upgrade(0,0);bool hot=false;for(int i=0;i<1000&&!hot;++i){registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));hot=values[0]==4;if(!hot)std::this_thread::sleep_for(std::chrono::milliseconds(1));}assert(hot&&values[1]==44);
 auto preferred=registry.incumbent_snapshot(0,0);assert(preferred.owner&&preferred.version==2&&*(const uint8_t*)preferred.pointers[0]==30);
 auto improved=Storage::allocate_and_fill(registry.candidate_budget(),sizes,[](size_t j,void*p,size_t n){memset(p,50+j,n);});assert(registry.submit_compact_candidate(0,0,improved,preferred.version));improved.reset();registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[0]==4&&values[1]==44);uint64_t prefptrs[3];H(hipMemcpy(prefptrs,prefill,24,hipMemcpyDeviceToHost));assert(*(const uint8_t*)prefptrs[0]==50);
 registry.request_demotion(0,0);registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[0]==16&&values[1]==50&&values[2]==51&&values[3]==52);assert(registry.maintenance_snapshot().owner.demoted>0);
 registry.request_demotion(0,0);registry.before_graph(stream);observe<<<1,32,0,stream>>>(table,formats,out);registry.after_graph(stream);H(hipStreamSynchronize(stream));H(hipMemcpy(values,out,20,hipMemcpyDeviceToHost));assert(values[0]==16&&values[1]==1);H(hipFree(prefill));
 // Wrong shapes are rejected before device publication.
 auto bad=Storage::allocate_and_fill(registry.candidate_budget(),std::array<size_t,3>{256,256,256},[](size_t,void*p,size_t n){memset(p,0,n);});bool rejected=false;try{registry.submit_compact_candidate(0,0,bad);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }for(void*p:owners)H(hipFree(p));H(hipFree(table));H(hipFree(formats));H(hipFree(out));H(hipStreamDestroy(stream));puts("owned compact16 atomic table publication and bounds PASS");}
