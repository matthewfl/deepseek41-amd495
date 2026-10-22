#include "deepseek4_cpu_roctx.h"
#include "expert_candidate_store.h"
#include "../common/official_fp4_index.h"
#include <atomic>
#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <unistd.h>

namespace luce::deepseek4::quantization {
namespace {
using Json = nlohmann::json;
bool hash(const std::string &s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
Json provenance(const Provenance &p) {
    if (p.layer < 0 || p.layer >= 40 || p.expert < 0 || p.expert >= 384 ||
        !hash(p.source_identity) || !hash(p.calibration_hash) || !hash(p.current_hash) ||
        !hash(p.older_hash) || p.calibration_hash == p.current_hash ||
        p.calibration_hash == p.older_hash || p.current_hash == p.older_hash)
        throw std::invalid_argument("candidate provenance/cohort identities");
    for (const auto &s : p.official_component_hashes)
        if (!hash(s))
            throw std::invalid_argument("official component hash");
    for (const auto &s : p.incumbent_component_hashes)
        if (!hash(s))
            throw std::invalid_argument("incumbent hash");
    return Json{{"layer", p.layer},
                {"expert", p.expert},
                {"generation", p.generation},
                {"source_identity", p.source_identity},
                {"official_components", p.official_component_hashes},
                {"incumbent_components", p.incumbent_component_hashes},
                {"calibration", p.calibration_hash},
                {"current_heldout", p.current_hash},
                {"older_heldout", p.older_hash}};
}
Json error(const Error &e) {
    return Json{{"squared_error", e.squared_error},
                {"reference_energy", e.reference_energy},
                {"max_absolute", e.max_absolute},
                {"values", e.values},
                {"samples", e.samples}};
}
Json evaluation(const Evaluation &e) {
    Json requests = Json::object();
    for (const auto &[key, value] : e.requests)
        requests[key] = Json{{"incumbent", error(value[0])}, {"candidate", error(value[1])}};
    return Json{{"incumbent", error(e.incumbent)},
                {"candidate", error(e.candidate)},
                {"requests", requests}};
}
Error read_error(const Json &j) {
    return {j.at("squared_error"), j.at("reference_energy"), j.at("max_absolute"), j.at("values"),
            j.at("samples")};
}
Evaluation read_evaluation(const Json &j) {
    Evaluation out{read_error(j.at("incumbent")), read_error(j.at("candidate")), {}};
    if (j.at("requests").size() > 64)
        throw std::runtime_error("bounded per-request evidence required");
    for (const auto &[key, value] : j.at("requests").items())
        out.requests[key] = {read_error(value.at("incumbent")), read_error(value.at("candidate"))};
    return out;
}
void write_file(const std::filesystem::path &p, const void *data, size_t bytes,
                const Checkpoint &alive) {
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
        throw std::runtime_error("candidate create failed");
    try {
        size_t done = 0;
        while (done < bytes) {
            checkpoint(alive);
            auto n = ::write(fd, static_cast<const char *>(data) + done,
                             std::min(bytes - done, size_t(1 << 20)));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("candidate write");
            done += n;
        }
        if (::fsync(fd))
            throw std::runtime_error("candidate fsync");
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}
void syncdir(const std::filesystem::path &p) {
    int fd = ::open(p.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        throw std::runtime_error("candidate directory open");
    int status = ::fsync(fd);
    ::close(fd);
    if (status)
        throw std::runtime_error("candidate directory fsync");
}
std::vector<uint8_t> read(const std::filesystem::path &p, size_t limit, const Checkpoint &alive) {
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        throw std::runtime_error("candidate read open");
    try {
        struct stat st{};
        if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
            uint64_t(st.st_size) > limit)
            throw std::runtime_error("candidate bounded regular file required");
        std::vector<uint8_t> out(size_t(st.st_size));
        size_t done = 0;
        while (done < out.size()) {
            checkpoint(alive);
            auto n = ::read(fd, out.data() + done, std::min(out.size() - done, size_t(1 << 20)));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("candidate short read");
            done += n;
        }
        ::close(fd);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}
} // namespace
std::string save_candidate(const std::filesystem::path &root, const Candidate &candidate,
                           const Provenance &p, const Checkpoint &alive, uint64_t max_store_bytes) {
    common::DeepSeek4CpuRoctxRange range("ds4.quant.persist",
        common::deepseek4_cpu_roctx_metadata(p.layer, p.expert));
    checkpoint(alive);
    if (!candidate.accepted || !improves(candidate.current, candidate.older))
        throw std::invalid_argument("unevaluated/regressing candidate cannot persist");
    if (p.calibration_hash != candidate.calibration_hash ||
        p.current_hash != candidate.current_hash || p.older_hash != candidate.older_hash)
        throw std::invalid_argument("candidate sample evidence mismatch");
    Json j{{"schema", 2},
           {"codec", "ggml-iq2xxs-q2k-imatrix-v1"},
           {"arithmetic", "cold-q8_1-f32-route-after-down-v1"},
           {"reference", "official-bf16-fp8per32-fp4-route-before-down-v1"},
           {"provenance", provenance(p)},
           {"current", evaluation(candidate.current)},
           {"older", evaluation(candidate.older)},
           {"current_prefill_bf16", evaluation(candidate.current_prefill)},
           {"older_prefill_bf16", evaluation(candidate.older_prefill)},
           {"prefill_quality_gate", "diagnostic_pending_native_kernel_qualification"},
           {"quality_approved", false}};
    size_t total = 0;
    for (int i = 0; i < 3; ++i) {
        const auto &w = candidate.weights[i];
        w.validate();
        total += w.payload.size();
        if (w.type != (i == 2 ? 10 : 16) || total > 32u << 20)
            throw std::invalid_argument("candidate types/byte budget");
        j["weights"].push_back(
            {{"type", w.type},
             {"rows", w.rows},
             {"cols", w.cols},
             {"bytes", w.payload.size()},
             {"sha256", ds41_official::detail::sha256(w.payload.data(), w.payload.size())}});
    }
    const auto text = j.dump();
    const auto id = ds41_official::detail::sha256(text.data(), text.size());
    std::filesystem::create_directories(root);
    if (std::filesystem::exists(root / id)) {
        (void)load_candidate(root, id, p, alive,
                             candidate.weights[0].payload.get_allocator().resource());
        return id;
    }
    // Single maintenance writer owns this directory. Include pending files;
    // never evict a sidecar whose version may still hold a serving lease.
    uint64_t disk_bytes = 0;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root)) {
        checkpoint(alive);
        if (entry.is_symlink())
            throw std::runtime_error("candidate store symlink");
        if (entry.is_regular_file()) {
            const auto n = entry.file_size();
            if (n > max_store_bytes - disk_bytes)
                throw std::runtime_error("candidate store quota exhausted");
            disk_bytes += n;
        }
    }
    if (text.size() > max_store_bytes - disk_bytes ||
        total > max_store_bytes - disk_bytes - text.size())
        throw std::runtime_error("candidate sidecar quota exhausted");
    static std::atomic<uint64_t> serial{0};
    const auto temp =
        root / (".pending-" + std::to_string(getpid()) + "-" + std::to_string(++serial));
    if (!std::filesystem::create_directory(temp))
        throw std::runtime_error("candidate temporary directory collision");
    try {
        for (int i = 0; i < 3; ++i) {
            const auto &w = candidate.weights[i];
            write_file(temp / (std::to_string(i) + ".bin"), w.payload.data(), w.payload.size(),
                       alive);
        }
        write_file(temp / "manifest.json", text.data(), text.size(), alive);
        syncdir(temp);
        checkpoint(alive);
        std::filesystem::rename(temp, root / id);
        syncdir(root);
        return id;
    } catch (...) {
        std::filesystem::remove_all(temp);
        throw;
    }
}
Candidate load_candidate(const std::filesystem::path &root, const std::string &id,
                         const Provenance &p, const Checkpoint &alive,
                         std::pmr::memory_resource *resource) {
    checkpoint(alive);
    if (!hash(id))
        throw std::invalid_argument("candidate id");
    if (std::filesystem::is_symlink(root / id))
        throw std::runtime_error("candidate directory symlink");
    const auto text = read(root / id / "manifest.json", 1 << 20, alive);
    if (ds41_official::detail::sha256(text.data(), text.size()) != id)
        throw std::runtime_error("candidate manifest hash");
    const auto j = Json::parse(text.begin(), text.end());
    if (j.at("schema") != 2 || j.at("codec") != "ggml-iq2xxs-q2k-imatrix-v1" ||
        j.at("provenance") != provenance(p) || j.at("weights").size() != 3 ||
        j.at("quality_approved") != false ||
        j.at("arithmetic") != "cold-q8_1-f32-route-after-down-v1" ||
        j.at("reference") != "official-bf16-fp8per32-fp4-route-before-down-v1")
        throw std::runtime_error("candidate provenance/schema mismatch");
    Candidate out(resource);
    out.current = read_evaluation(j.at("current"));
    out.older = read_evaluation(j.at("older"));
    out.current_prefill = read_evaluation(j.at("current_prefill_bf16"));
    out.older_prefill = read_evaluation(j.at("older_prefill_bf16"));
    out.calibration_hash = p.calibration_hash;
    out.current_hash = p.current_hash;
    out.older_hash = p.older_hash;
    if (!improves(out.current, out.older))
        throw std::runtime_error("candidate quality gate lost");
    size_t total = 0;
    for (int i = 0; i < 3; ++i) {
        const auto &a = j.at("weights").at(i);
        auto &w = out.weights[i];
        w.type = a.at("type");
        w.rows = a.at("rows");
        w.cols = a.at("cols");
        if (w.type != (i == 2 ? 10 : 16) || !w.rows || w.rows > 8192 || !w.cols || w.cols > 8192 ||
            w.cols % 256)
            throw std::runtime_error("candidate geometry");
        const auto bytes = w.rows * w.row_bytes();
        total += bytes;
        if (bytes != a.at("bytes") || total > 32u << 20)
            throw std::runtime_error("candidate bounds");
        w.payload.resize(bytes);
        const auto path = root / id / (std::to_string(i) + ".bin");
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0)
            throw std::runtime_error("candidate payload open");
        try {
            struct stat st{};
            if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
                size_t(st.st_size) != bytes)
                throw std::runtime_error("candidate payload exact size");
            for (size_t offset = 0; offset < bytes;) {
                checkpoint(alive);
                const size_t n = std::min(bytes - offset, size_t(1 << 20));
                ds41_official::detail::pread_exact(fd, w.payload.data() + offset, n, offset);
                offset += n;
            }
            ::close(fd);
        } catch (...) {
            ::close(fd);
            throw;
        }
        w.validate();
        if (ds41_official::detail::sha256(w.payload.data(), w.payload.size()) !=
            a.at("sha256").get<std::string>())
            throw std::runtime_error("candidate payload hash");
    }
    checkpoint(alive);
    // Historical local evidence is not current-run approval. The idle worker
    // must recompute current+frozen-anchor errors before any admission/publication.
    out.accepted = false;
    return out;
}
Candidate load_historical_candidate(const std::filesystem::path &root, const std::string &id,
                                    const Provenance &binding, const Checkpoint &alive,
                                    std::pmr::memory_resource *resource) {
    if (!hash(id))
        throw std::invalid_argument("historical candidate identity");
    const auto text = read(root / id / "manifest.json", 1 << 20, alive);
    if (ds41_official::detail::sha256(text.data(), text.size()) != id)
        throw std::runtime_error("historical manifest hash");
    const auto j = Json::parse(text.begin(), text.end());
    const auto &v = j.at("provenance");
    Provenance original;
    original.layer = v.at("layer");
    original.expert = v.at("expert");
    original.generation = v.at("generation");
    original.source_identity = v.at("source_identity");
    original.official_component_hashes =
        v.at("official_components").get<std::array<std::string, 6>>();
    original.incumbent_component_hashes =
        v.at("incumbent_components").get<std::array<std::string, 3>>();
    original.calibration_hash = v.at("calibration");
    original.current_hash = v.at("current_heldout");
    original.older_hash = v.at("older_heldout");
    if (original.layer != binding.layer || original.expert != binding.expert ||
        original.source_identity != binding.source_identity ||
        original.official_component_hashes != binding.official_component_hashes)
        throw std::runtime_error("historical candidate official binding mismatch");
    return load_candidate(root, id, original, alive, resource);
}
namespace {
std::filesystem::path rollback_path(const std::filesystem::path &root, int layer, int expert) {
    if (layer < 0 || layer >= 40 || expert < 0 || expert >= 384)
        throw std::invalid_argument("rollback expert");
    return root / ".rollback" / (std::to_string(layer) + "-" + std::to_string(expert) + ".json");
}
} // namespace
void write_rollback_selection(const std::filesystem::path &root, int layer, int expert,
                              uint64_t generation, const std::string &source,
                              const std::string &current, const std::string &target, bool committed,
                              const Checkpoint &alive, bool aborted) {
    (void)rollback_artifact_id(current);
    (void)rollback_artifact_id(target);
    if (!hash(source))
        throw std::invalid_argument("rollback source identity");
    checkpoint(alive);
    std::filesystem::create_directories(root);
    Json j{{"schema", 1},
           {"source", source},
           {"layer", layer},
           {"expert", expert},
           {"expected_version", generation},
           {"quarantined", current},
           {"selected", target},
           {"committed", committed},
           {"aborted", aborted}};
    const auto path = rollback_path(root, layer, expert);
    std::filesystem::create_directories(path.parent_path());
    syncdir(root); // Persist the journal directory entry too.
    const auto pending = path.string() + ".pending";
    // Single native worker owns rollback journal writes; readers never see partial JSON.
    std::error_code ignored;
    std::filesystem::remove(pending, ignored);
    const auto text = j.dump();
    write_file(pending, text.data(), text.size(), alive);
    syncdir(path.parent_path());
    checkpoint(alive);
    std::filesystem::rename(pending, path);
    syncdir(path.parent_path());
}
std::optional<std::string> rollback_selected_candidate(const std::filesystem::path &root, int layer,
                                                       int expert, const std::string &source,
                                                       const Checkpoint &alive) {
    const auto path = rollback_path(root, layer, expert);
    if (!std::filesystem::exists(path))
        return {};
    const auto text = read(path, 4096, alive);
    const auto j = Json::parse(text.begin(), text.end());
    if (j.at("schema") != 1 || j.at("source") != source || j.at("layer") != layer ||
        j.at("expert") != expert)
        throw std::runtime_error("rollback selection source mismatch");
    if (j.value("aborted", false))
        return {};
    const std::string selected = j.at("selected");
    (void)rollback_artifact_id(selected);
    const std::string quarantined = j.at("quarantined");
    (void)rollback_artifact_id(quarantined);
    if (selected == quarantined)
        throw std::runtime_error("rollback selection is quarantined");
    return selected;
}
bool candidate_quarantined(const std::filesystem::path &root, const std::string &id, int layer,
                           int expert, const std::string &source, const Checkpoint &alive,
                           const RollbackRecoveryObserver &observer) {
    const auto path = rollback_path(root, layer, expert);
    if (!std::filesystem::exists(path))
        return false;
    const auto text = read(path, 4096, alive);
    const auto j = Json::parse(text.begin(), text.end());
    if (j.at("schema") != 1 || j.at("source") != source || j.at("layer") != layer ||
        j.at("expert") != expert)
        throw std::runtime_error("rollback selection source mismatch");
    if (j.value("aborted", false))
        return false;
    // An interrupted intent is conservative: do not reintroduce its rejected ID.
    if (j.at("quarantined") != id)
        return false;
    const std::string selected = j.at("selected");
    (void)rollback_artifact_id(selected);
    (void)rollback_artifact_id(id);
    if (selected == id)
        throw std::runtime_error("rollback selection is quarantined");
    checkpoint(alive);
    if (observer) {
        // This is the real discovery exclusion, not an HTTP-side journal read.
        observer(layer, expert, {source, selected, id, j.at("committed").get<bool>(), false, 1});
    }
    return true;
}
CandidateDiscoverySlice discover_candidate_slice(
        CandidateDiscoveryCursor &cursor, const std::filesystem::path &root,
        const Provenance &expected, const Checkpoint &alive, size_t maximum,
        const RollbackRecoveryObserver &observer) {
    if (maximum == 0 || maximum > 8)
        throw std::invalid_argument("candidate discovery bound");
    CandidateDiscoverySlice result;
    auto &out = result.candidates;
    const auto same_binding = [](const Provenance &a, const Provenance &b) {
        return a.layer == b.layer && a.expert == b.expert &&
            a.source_identity == b.source_identity &&
            a.official_component_hashes == b.official_component_hashes &&
            a.incumbent_component_hashes == b.incumbent_component_hashes;
    };
    try {
        checkpoint(alive);
        if (!cursor.started_ || cursor.root_ != root || !same_binding(cursor.binding_, expected)) {
            cursor = CandidateDiscoveryCursor{};
            cursor.root_ = root;
            cursor.binding_ = expected;
            if (!std::filesystem::exists(root)) {
                result.scan_complete = true;
                return result;
            }
            cursor.next_ = std::filesystem::directory_iterator(root);
            cursor.started_ = true;
        }
        const std::filesystem::directory_iterator end;
        for (; cursor.next_ != end && result.entries_scanned < 1024; ++cursor.next_) {
            checkpoint(alive);
            ++result.entries_scanned;
            const auto &entry = *cursor.next_;
            const auto id = entry.path().filename().string();
            if (!hash(id) || entry.is_symlink() || !entry.is_directory())
                continue;
            try {
                if (candidate_quarantined(root, id, expected.layer, expected.expert,
                                          expected.source_identity, alive, observer))
                    continue;
                const auto text = read(entry.path() / "manifest.json", 1 << 20, alive);
                if (ds41_official::detail::sha256(text.data(), text.size()) != id)
                    continue;
                const auto j = Json::parse(text.begin(), text.end());
                if (j.at("schema") != 2 || j.at("codec") != "ggml-iq2xxs-q2k-imatrix-v1" ||
                    j.at("quality_approved") != false || j.at("weights").size() != 3 ||
                    j.at("arithmetic") != "cold-q8_1-f32-route-after-down-v1" ||
                    j.at("reference") != "official-bf16-fp8per32-fp4-route-before-down-v1")
                    continue;
                const auto &v = j.at("provenance");
                Provenance p;
                p.layer = v.at("layer");
                p.expert = v.at("expert");
                p.generation = v.at("generation");
                p.source_identity = v.at("source_identity");
                p.official_component_hashes =
                    v.at("official_components").get<std::array<std::string, 6>>();
                p.incumbent_component_hashes =
                    v.at("incumbent_components").get<std::array<std::string, 3>>();
                p.calibration_hash = v.at("calibration");
                p.current_hash = v.at("current_heldout");
                p.older_hash = v.at("older_heldout");
                (void)provenance(p);
                if (p.layer != expected.layer || p.expert != expected.expert ||
                    p.source_identity != expected.source_identity ||
                    p.official_component_hashes != expected.official_component_hashes ||
                    p.incumbent_component_hashes != expected.incumbent_component_hashes)
                    continue;
                out.push_back({id, std::move(p)});
                // Directory iteration order is unspecified. Retain only bounded best
                // proposals while scanning, highest recorded generation then immutable ID.
                std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
                    if (a.provenance.generation != b.provenance.generation)
                        return a.provenance.generation > b.provenance.generation;
                    return a.id < b.id;
                });
                if (out.size() > maximum)
                    out.pop_back();
            } catch (const std::bad_alloc &) {
                throw;
            } catch (...) {
                checkpoint(alive); /* Corrupt/incomplete sidecars never publish. */
            }

        }
        result.scan_complete = cursor.next_ == end;
        if (result.scan_complete) cursor.started_ = false;
    } catch (const std::filesystem::filesystem_error &error) {
        // Directory replacement/removal invalidates the walk. Report one failed
        // slice and retry a fresh sweep on a later admitted maintenance tick.
        cursor = CandidateDiscoveryCursor{};
        result.candidates.clear();
        result.error = error.what();
    }
    return result;
}
std::vector<StoredCandidate> discover_candidates(const std::filesystem::path &root,
                                                 const Provenance &expected,
                                                 const Checkpoint &alive, size_t maximum,
                                                 const RollbackRecoveryObserver &observer) {
    CandidateDiscoveryCursor cursor;
    return discover_candidate_slice(cursor, root, expected, alive, maximum, observer).candidates;
}

std::string sample_digest(std::span<const WeightedSample> samples) {
    ds41_official::detail::Sha256Ctx ctx;
    ds41_official::detail::sha256_init(ctx);
    for (const auto &s : samples) {
        // Explicit boundaries and float storage hashes prevent ambiguous tuples;
        // source samples contain no raw request names, only opaque request hash.
        Json j{{"request", s.request_hash},
               {"position", s.position},
               {"epoch", s.precision_epoch},
               {"routing", s.routing},
               {"width", s.input.size()},
               {"values",
                ds41_official::detail::sha256(s.input.data(), s.input.size() * sizeof(float))}};
        const auto text = j.dump() + "\n";
        ds41_official::detail::sha256_update(ctx, reinterpret_cast<const uint8_t *>(text.data()),
                                             text.size());
    }
    return ds41_official::detail::sha256_final(ctx);
}
std::string activation_digest(std::span<const float> values) {
    if (values.empty() || values.size() > 8192)
        throw std::invalid_argument("bounded activation hash required");
    return ds41_official::detail::sha256(values.data(), values.size_bytes());
}
} // namespace luce::deepseek4::quantization
