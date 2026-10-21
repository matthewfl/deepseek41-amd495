#include "deepseek4/adaptive_mixed_registry.h"

#include <cassert>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <thread>

using Registry = luce::deepseek4::AdaptiveMixedRegistry;
using Storage = luce::common::PinnedExpertStorage;
using namespace luce::deepseek4;

namespace {
void hip_check(hipError_t error) {
    if (error != hipSuccess)
        throw std::runtime_error(hipGetErrorString(error));
}
template <class Predicate> void await(Predicate ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= end)
            throw std::runtime_error("rollback fixture deadline expired");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

// Real device tables and stream completion; no checkpoint or model load.
struct DeviceTables {
    hipStream_t stream = nullptr;
    uint64_t *pointers = nullptr;
    uint8_t *formats = nullptr;
    std::vector<uint64_t> baseline = std::vector<uint64_t>(6);
    DeviceTables() {
        hip_check(hipStreamCreate(&stream));
        hip_check(hipMalloc(&pointers, 6 * sizeof(uint64_t)));
        hip_check(hipMalloc(&formats, 1));
        hip_check(hipMemset(formats, 16, 1));
    }
    ~DeviceTables() {
        (void)hipStreamSynchronize(stream);
        (void)hipFree(pointers);
        (void)hipFree(formats);
        (void)hipStreamDestroy(stream);
    }
    std::pair<uint8_t, uint64_t> selected() {
        uint8_t format = 0;
        uint64_t pointer = 0;
        hip_check(hipMemcpyAsync(&format, formats, 1, hipMemcpyDeviceToHost, stream));
        hip_check(hipMemcpyAsync(&pointer, pointers, 8, hipMemcpyDeviceToHost, stream));
        hip_check(hipStreamSynchronize(stream));
        return {format, pointer};
    }
};

enum class Scenario { restore, native_overlay, stale_publication, uncertain_intent };

void check_restore(Scenario scenario) {
    const bool native_overlay = scenario == Scenario::native_overlay;
    const bool stale_publication = scenario == Scenario::stale_publication;
    DeviceTables device;
    const std::array<size_t, 3> sizes{16896, 16896, 21504};
    Registry registry(256, 256, 1, 8 << 20,
        [](int, int, auto &budget) {
            return Storage::allocate_and_fill(budget,
                std::array<size_t, 6>{32768, 32768, 32768, 2048, 2048, 2048},
                [](size_t, void *out, size_t count) { std::memset(out, 44, count); });
        }, 0, false, true);
    // Supply the immutable source geometry used by production restore admission.
    // Keep one real catalog group resident throughout this publication test.
    const auto pool = registry.owner_metadata_pool();
    hipMemAllocationProp allocation{};
    allocation.type = hipMemAllocationTypePinned;
    allocation.location.type = hipMemLocationTypeDevice;
    allocation.location.id = 0;
    size_t granule = 0;
    hip_check(hipMemGetAllocationGranularity(&granule, &allocation,
                                            hipMemAllocationGranularityMinimum));
    assert(granule);
    auto backing_sizes = sizes;
    for (auto &bytes : backing_sizes) bytes = ((bytes + granule - 1) / granule) * granule;
    auto arena = std::make_shared<luce::common::VmmExpertArena>(0, 1, 1, backing_sizes, true, pool);
    auto baseline_budget = std::make_shared<luce::common::PinnedExpertBudget>(arena->group_bytes());
    const auto load_baseline = [arena, baseline_budget](int, size_t group) {
        return arena->load(*baseline_budget, group, [](size_t, void *out, size_t count) {
            hip_check(hipMemset(out, 1, count));
        });
    };
    auto catalog = luce::common::VmmBaselineCatalog::create_pinned(pool, load_baseline);
    catalog->adopt(0, 0, load_baseline(0, 0));
    catalog->start();
    for (int part = 0; part < 3; ++part)
        device.baseline[part] = reinterpret_cast<uintptr_t>(arena->projection_base(part));
    hip_check(hipMemcpy(device.pointers, device.baseline.data(), 48, hipMemcpyHostToDevice));
    registry.bind_layer(0, device.pointers, device.formats, device.baseline);
    const auto close_file = [](FILE *file) { (void)std::fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> source(std::tmpfile(), close_file);
    assert(source);
    const std::vector<uint8_t> canonical_bytes(sizes[0] + sizes[1] + sizes[2], 1);
    assert(std::fwrite(canonical_bytes.data(), 1, canonical_bytes.size(), source.get()) ==
           canonical_bytes.size());
    assert(std::fflush(source.get()) == 0);
    const std::vector<luce::common::CanonicalExpertFile::LayerSpec> geometry{
        {0, 1, sizes, {0, sizes[0], sizes[0] + sizes[1]}, {0, 0, 0}}};
    auto canonical = luce::common::pinned_shared_owner<luce::common::CanonicalExpertFile>(
        pool, fileno(source.get()), geometry, pool);
    registry.bind_baseline_catalog(catalog, 1, canonical);
    registry.before_graph(device.stream);
    const auto payload = [&](uint8_t value) {
        return Storage::allocate_and_fill(registry.candidate_budget(), sizes,
            [value](size_t, void *out, size_t count) { std::memset(out, value, count); });
    };
    const std::string a(64, 'a'), b(64, 'b');
    unsigned intents = 0, commits = 0, commit_attempts = 0;
    std::atomic<bool> loader_entered{false}, release_loader{!stale_publication};
    std::atomic<unsigned> aborts{0};
    registry.configure_rollback_services(
        [&](int layer, int expert, const std::string &id, const maintenance::IdleLease &lease) {
            assert(layer == 0 && expert == 0 && id == a);
            lease.checkpoint();
            loader_entered.store(true);
            await([&] { return release_loader.load(); });
            return payload(20);
        },
        [&](const RollbackStatus &status, const std::string &current, bool committed, bool aborted,
            const maintenance::IdleLease &lease) {
            lease.checkpoint();
            assert(status.target_id == a && current == b);
            if (aborted) {
                ++aborts;
                return;
            }
            if (committed) {
                if (++commit_attempts == 1 && native_overlay)
                    throw std::runtime_error("injected durable commit failure");
                ++commits;
            } else {
                ++intents;
                if (scenario == Scenario::uncertain_intent)
                    throw std::runtime_error("injected failure after intent publication");
            }
        });
    const auto publish = [&](uint8_t value, uint64_t previous, const std::string &id) {
        assert(registry.submit_compact_candidate(0, 0, payload(value), previous, id));
        await([&] {
            registry.before_graph(device.stream);
            registry.after_graph(device.stream);
            hip_check(hipStreamSynchronize(device.stream));
            return registry.expert_rollback_info(0, 0).version == previous + 1;
        });
    };
    publish(20, 0, a);
    publish(30, 1, b);
    if (native_overlay) {
        registry.request_upgrade(0, 0);
        await([&] {
            registry.before_graph(device.stream);
            registry.after_graph(device.stream);
            return device.selected().first == 4;
        });
    }
    const auto before = registry.expert_rollback_info(0, 0);
    assert(before.version == 2 && before.rollback_available);
    assert(before.current_id == b && before.previous_id == a);
    assert(registry.request_expert_rollback(0, 0, 1).state == RollbackState::stale);
    const auto operation = registry.request_expert_rollback(0, 0, before.version);
    assert(operation.operation && operation.target_id == a);
    if (scenario == Scenario::uncertain_intent) {
        await([&] {
            registry.before_graph(device.stream);
            registry.after_graph(device.stream);
            const auto status = registry.expert_rollback_status(operation.operation);
            return status && status->state == RollbackState::failed && aborts.load() == 1;
        });
        const auto incumbent = registry.incumbent_snapshot(0, 0);
        assert(incumbent.version == 2 && commits == 0);
        assert(*reinterpret_cast<const uint8_t *>(incumbent.pointers[0]) == 30);
        return;
    }
    if (stale_publication) {
        await([&] { return loader_entered.load(); });
        publish(40, 2, std::string(64, 'c'));
        release_loader.store(true);
        await([&] {
            registry.before_graph(device.stream);
            registry.after_graph(device.stream);
            const auto status = registry.expert_rollback_status(operation.operation);
            assert(status && status->state != RollbackState::failed);
            return status->state == RollbackState::stale && aborts.load() == 1;
        });
        const auto incumbent = registry.incumbent_snapshot(0, 0);
        assert(incumbent.version == 3);
        assert(*reinterpret_cast<const uint8_t *>(incumbent.pointers[0]) == 40);
        assert(commits == 0);
        return;
    }
    await([&] {
        registry.before_graph(device.stream);
        registry.after_graph(device.stream);
        const auto status = registry.expert_rollback_status(operation.operation);
        assert(status && status->state != RollbackState::failed);
        return status->state == RollbackState::published;
    });
    const auto restored = registry.incumbent_snapshot(0, 0);
    assert(restored.version == 3 && restored.owner);
    assert(*reinterpret_cast<const uint8_t *>(restored.pointers[0]) == 20);
    const auto after = registry.expert_rollback_info(0, 0);
    assert(after.current_id == a && !after.rollback_available);
    const auto [format, pointer] = device.selected();
    assert(format == (native_overlay ? 4 : 16));
    assert(*reinterpret_cast<const uint8_t *>(pointer) == (native_overlay ? 44 : 20));
    assert(intents == 1 && commits == 1);
    assert(commit_attempts == (native_overlay ? 2u : 1u));
    hip_check(hipStreamSynchronize(device.stream));
    registry.shutdown_maintenance();
    bool stopped = false;
    try {
        (void)registry.request_expert_rollback(0, 0, after.version);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error("shutdown must reject control work before validating expert history");
    } catch (const std::logic_error &) {
        stopped = true;
    }
    assert(stopped);
}
} // namespace

int main() {
    hip_check(hipSetDevice(0));
    check_restore(Scenario::restore);
    check_restore(Scenario::native_overlay);
    check_restore(Scenario::stale_publication);
    check_restore(Scenario::uncertain_intent);
    std::cout << "PASS: versioned asynchronous rollback, real device publication and native overlay preservation\n";
}
