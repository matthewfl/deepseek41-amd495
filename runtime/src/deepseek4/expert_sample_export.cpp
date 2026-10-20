#include "expert_sample_export.h"
#include "../common/official_fp4_index.h"
#include <cstdlib>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <set>
#include <mutex>
namespace luce::deepseek4::maintenance {
namespace {
struct ExportSelection {
    std::mutex mutex;
    std::string configuration;
    int layer = -1, expert = -1;
    uint64_t ordinal = 0;
};
ExportSelection selection;
bool qualifying_cohort(const SampleBatch &batch) {
    std::set<uint64_t> train, validation;
    std::set<std::string> activations;
    for (const auto &s : batch.samples) {
        if (!s.backing || !s.values || s.width != 5120 || !s.request_hash ||
            !std::isfinite(s.routing) || s.layer != batch.layer || s.expert != batch.expert ||
            s.split != request_split(s.request_hash))
            throw std::invalid_argument("automatic calibration target provenance");
        for (size_t i = 0; i < s.width; ++i)
            if (!std::isfinite(s.values[i]))
                throw std::invalid_argument("automatic calibration target nonfinite input");
        if (!activations.insert(ds41_official::detail::sha256(s.values, s.width * sizeof(float)))
                 .second)
            continue;
        (s.split == SampleSplit::train ? train : validation).insert(s.request_hash);
    }
    return train.size() >= 2 && validation.size() >= 2;
}
void write_all(int fd, const void *p, size_t bytes) {
    auto *b = static_cast<const char *>(p);
    while (bytes) {
        const auto n = ::write(fd, b, bytes);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("calibration export write");
        b += n;
        bytes -= size_t(n);
    }
}
struct File {
    int fd = -1;
    explicit File(const std::string &path) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd < 0)
            throw std::runtime_error("calibration export exclusive open");
    }
    ~File() {
        if (fd >= 0)
            ::close(fd);
    }
};
} // namespace
void export_calibration_samples(const SampleBatch &batch, const IdleLease &idle) {
    const char *directory = std::getenv("LUCE_DS41_CALIBRATION_EXPORT_DIR");
    if (!directory || !*directory)
        return;
    const char *layer = std::getenv("LUCE_DS41_CALIBRATION_EXPORT_LAYER");
    const char *expert = std::getenv("LUCE_DS41_CALIBRATION_EXPORT_EXPERT");
    if (!layer || !expert)
        throw std::invalid_argument("calibration export requires explicit layer/expert");
    const bool automatic = std::string(layer) == "auto" && std::string(expert) == "auto";
    if ((std::string(layer) == "auto" || std::string(expert) == "auto") && !automatic)
        throw std::invalid_argument("automatic calibration selectors must both be auto");
    // Optional diagnostic callers never wait for another export job's file IO.
    std::unique_lock<std::mutex> lock(selection.mutex, std::try_to_lock);
    if (!lock)
        return;
    const std::string configuration = std::string(directory) + "\n" + layer + "\n" + expert;
    if (selection.configuration != configuration) {
        selection.configuration = configuration;
        selection.layer = selection.expert = -1;
        selection.ordinal = 0;
    }
    auto number = [](const char *s, int max) {
        char *end = nullptr;
        long n = std::strtol(s, &end, 10);
        if (!*s || *end || n < 0 || n >= max)
            throw std::invalid_argument("calibration export selector");
        return int(n);
    };
    if (automatic) {
        if (batch.layer < 0 || batch.layer >= 40 || batch.expert < 0 || batch.expert >= 384)
            throw std::invalid_argument("automatic calibration target bounds");
        if (selection.layer < 0) {
            idle.checkpoint();
            if (!qualifying_cohort(batch))
                return;
            idle.checkpoint();
            selection.layer = batch.layer;
            selection.expert = batch.expert;
        }
        if (batch.layer != selection.layer || batch.expert != selection.expert)
            return;
    } else if (batch.layer != number(layer, 40) || batch.expert != number(expert, 384))
        return;
    idle.checkpoint();
    if (::mkdir(directory, 0700) && errno != EEXIST)
        throw std::runtime_error("calibration export mkdir");
    struct stat st{};
    if (::lstat(directory, &st) || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & 0077))
        throw std::runtime_error("calibration export needs private owned directory");
    // Four overwrite-only cohort slots: at most 96 x-vectors (~1.9 MiB), never
    // unbounded disk logging. Manifest hashes detect interrupted/mismatched pairs.
    // Request generations often advance by multiples of four. Rotate by actual
    // successful exports so that those strides cannot collapse all four slots.
    const std::string base =
        std::string(directory) + "/cohort-" + std::to_string(selection.ordinal % 4);
    const std::string temp = base + ".tmp-" + std::to_string(::getpid());
    const std::string raw = temp + ".f32", meta = temp + ".json";
    try {
        File data(raw);
        nlohmann::json manifest = {{"schema", "ds41-actual-calibration-v1"},
                                   {"layer", batch.layer},
                                   {"expert", batch.expert},
                                   {"generation", batch.generation},
                                   {"width", 5120},
                                   {"dtype", "little-endian-f32"},
                                   {"synthetic", false},
                                   {"records", nlohmann::json::array()}};
        std::set<std::string> hashes;
        size_t offset = 0;
        for (const auto &s : batch.samples) {
            idle.checkpoint();
            if (manifest["records"].size() == 24)
                break;
            if (!s.backing || !s.values || !s.request_hash || s.width != 5120 ||
                s.layer != batch.layer || s.expert != batch.expert ||
                s.split != request_split(s.request_hash) || !std::isfinite(s.routing))
                throw std::invalid_argument("calibration export provenance");
            for (size_t i = 0; i < s.width; ++i)
                if (!std::isfinite(s.values[i]))
                    throw std::invalid_argument("nonfinite calibration input");
            const size_t bytes = s.width * sizeof(float);
            const auto digest = ds41_official::detail::sha256(s.values, bytes);
            if (!hashes.insert(digest).second)
                continue;
            write_all(data.fd, s.values, bytes);
            manifest["records"].push_back(
                {{"offset", offset},
                 {"bytes", bytes},
                 {"activation_sha256", digest},
                 {"request_hash", s.request_hash},
                 {"position", s.position},
                 {"precision_epoch", s.precision_epoch},
                 {"split", s.split == SampleSplit::train ? "train" : "validation"},
                 {"phase", s.phase == SamplePhase::decode ? "decode" : "prefill"},
                 {"routing", s.routing}});
            offset += bytes;
        }
        if (::fsync(data.fd))
            throw std::runtime_error("calibration export fsync");
        manifest["bytes"] = offset;
        const auto text = manifest.dump(2);
        File metadata(meta);
        write_all(metadata.fd, text.data(), text.size());
        if (::fsync(metadata.fd))
            throw std::runtime_error("calibration export manifest fsync");
        idle.checkpoint();
        if (::rename(raw.c_str(), (base + ".f32").c_str()) ||
            ::rename(meta.c_str(), (base + ".json").c_str()))
            throw std::runtime_error("calibration export publish");
        ++selection.ordinal;
    } catch (...) {
        ::unlink(raw.c_str());
        ::unlink(meta.c_str());
        throw;
    }
}
} // namespace luce::deepseek4::maintenance
