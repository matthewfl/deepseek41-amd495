// Disk-backed prefix cache implementation.

#include "disk_prefix_cache.h"
#include "worker_boundary.h"
#include "common/sha1.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <system_error>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace luce::common {

namespace fs = std::filesystem;

// ─── Utility ────────────────────────────────────────────────────────────

static std::string hex(const uint8_t * data, int len) {
    static const char hex_chars[] = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (int i = 0; i < len; ++i) {
        out.push_back(hex_chars[data[i] >> 4]);
        out.push_back(hex_chars[data[i] & 0x0f]);
    }
    return out;
}

static bool mkdir_p(const std::string & path) {
    std::error_code ec;
    if (fs::is_directory(path, ec)) return true;
    fs::create_directories(path, ec);
    return fs::is_directory(path, ec);
}

static uint64_t now_unix() {
    return (uint64_t)std::time(nullptr);
}

const char * disk_prefix_cache_mode_name(DiskPrefixCacheMode mode) {
    switch (mode) {
        case DiskPrefixCacheMode::Off:   return "off";
        case DiskPrefixCacheMode::Full:  return "full";
        case DiskPrefixCacheMode::Auto:  return "auto";
        case DiskPrefixCacheMode::Fixed: return "fixed";
    }
    return "full";
}

std::string disk_prefix_cache_policy_name(const DiskPrefixCachePolicy & policy) {
    std::string base;
    if (policy.mode == DiskPrefixCacheMode::Fixed) {
        base = "fixed:" + std::to_string(policy.fixed_tokens);
    } else if (policy.mode == DiskPrefixCacheMode::Auto) {
        base = "auto:" + std::to_string(policy.auto_window);
    } else {
        base = disk_prefix_cache_mode_name(policy.mode);
    }
    if (policy.compress) base += "+compress";
    return base;
}

bool parse_disk_prefix_cache_policy(const std::string & value,
                                    DiskPrefixCachePolicy & out) {
    std::string v;
    v.reserve(value.size());
    for (char c : value) v.push_back((char)std::tolower((unsigned char)c));

    if (v == "off" || v == "none" || v == "disabled") {
        out = {};
        out.mode = DiskPrefixCacheMode::Off;
        return true;
    }
    if (v == "full" || v == "full-prefix") {
        out = {};
        out.mode = DiskPrefixCacheMode::Full;
        return true;
    }
    if (v == "auto") {
        out = {};
        out.mode = DiskPrefixCacheMode::Auto;
        return true;
    }

    const std::string auto_prefix = "auto:";
    if (v.rfind(auto_prefix, 0) == 0) {
        char * end = nullptr;
        long n = std::strtol(v.c_str() + auto_prefix.size(), &end, 10);
        if (!end || *end != '\0' || n <= 0 || n > 1000000) return false;
        out = {};
        out.mode = DiskPrefixCacheMode::Auto;
        out.auto_window = (int)n;
        return true;
    }

    char * end = nullptr;
    long n = std::strtol(v.c_str(), &end, 10);
    if (end && *end == '\0' && n > 0 && n <= 1000000) {
        out = {};
        out.mode = DiskPrefixCacheMode::Fixed;
        out.fixed_tokens = (int)n;
        return true;
    }
    return false;
}

bool apply_request_scope_override(DiskPrefixCachePolicy & server_policy,
                                  const std::string & scope_str) {
    DiskPrefixCachePolicy parsed;
    if (!parse_disk_prefix_cache_policy(scope_str, parsed)) {
        return false;
    }
    // Preserve server-level flags (e.g. compress) across the scope override.
    parsed.compress = server_policy.compress;
    server_policy = parsed;
    return true;
}

static bool valid_boundary(int n, int full_len) {
    return n > 0 && n <= full_len;
}

std::vector<int> disk_prefix_cache_full_lookup_lengths(
        int prompt_len,
        const std::vector<int> & boundaries,
        int min_tokens) {
    std::vector<int> out;
    // Nothing shorter than the persistence minimum is ever written, so such
    // lengths are not worth a probe.
    if (prompt_len >= min_tokens) out.push_back(prompt_len);
    for (auto it = boundaries.rbegin(); it != boundaries.rend(); ++it) {
        if (*it >= min_tokens && *it < prompt_len) out.push_back(*it);
    }
    return out;
}

int disk_prefix_cache_fixed_boundary(const DiskPrefixCachePolicy & policy,
                                     int full_len,
                                     int min_tokens) {
    if (policy.mode != DiskPrefixCacheMode::Fixed) return 0;
    if (policy.fixed_tokens < min_tokens) return 0;
    return valid_boundary(policy.fixed_tokens, full_len) ? policy.fixed_tokens : 0;
}

static int lcp_len(const std::vector<int32_t> & a,
                   const std::vector<int32_t> & b) {
    const int n = std::min((int)a.size(), (int)b.size());
    int i = 0;
    while (i < n && a[(size_t)i] == b[(size_t)i]) i++;
    return i;
}

static int floor_to_safe_boundary(int n, const std::vector<int> & safe_boundaries) {
    if (n <= 0) return 0;
    if (safe_boundaries.empty()) return n;

    int best = 0;
    for (int b : safe_boundaries) {
        if (b > 0 && b <= n) best = std::max(best, b);
    }
    return best;
}

int disk_prefix_cache_auto_boundary(
    const std::vector<int32_t> & prompt_ids,
    const std::vector<std::vector<int32_t>> & recent_prompts,
    int window,
    const std::vector<int> & safe_boundaries,
    int min_tokens) {
    if (prompt_ids.empty() || recent_prompts.empty() || window <= 0) return 0;

    const int n_recent = std::min(window, (int)recent_prompts.size());
    int common = 0;
    for (int i = 0; i < n_recent; ++i) {
        common = std::max(common, lcp_len(prompt_ids, recent_prompts[(size_t)i]));
    }
    common = floor_to_safe_boundary(common, safe_boundaries);
    return common >= min_tokens ? common : 0;
}

// Mutable LRU timestamp; excluded from the manifest checksum.
static void write_u64(FILE *f, uint64_t value) { std::fwrite(&value, 8, 1, f); }

// ─── Checksum ───────────────────────────────────────────────────────────
// Streaming XXH64 (seed 0): fast enough for multi-GB payloads, unlike SHA-1,
// and detects bit flips and torn writes in any part of the file.
namespace {
class Checksum64 {
public:
    Checksum64() {
        v_[0] = P1 + P2;
        v_[1] = P2;
        v_[2] = 0;
        v_[3] = 0 - P1;
    }
    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *)data;
        total_ += n;
        if (buf_len_ > 0) {
            const size_t take = std::min(n, sizeof(buf_) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ < sizeof(buf_)) return;
            stripe(buf_);
            buf_len_ = 0;
        }
        while (n >= 32) {
            stripe(p);
            p += 32;
            n -= 32;
        }
        if (n > 0) {
            std::memcpy(buf_, p, n);
            buf_len_ = n;
        }
    }
    uint64_t digest() const {
        uint64_t h;
        if (total_ >= 32) {
            h = rotl(v_[0], 1) + rotl(v_[1], 7) + rotl(v_[2], 12) + rotl(v_[3], 18);
            for (int i = 0; i < 4; ++i) h = merge(h, v_[i]);
        } else {
            h = P5;
        }
        h += total_;
        const uint8_t * p = buf_;
        size_t n = buf_len_;
        while (n >= 8) {
            h ^= round(0, read64(p));
            h = rotl(h, 27) * P1 + P4;
            p += 8;
            n -= 8;
        }
        if (n >= 4) {
            uint32_t w;
            std::memcpy(&w, p, 4);
            h ^= (uint64_t)w * P1;
            h = rotl(h, 23) * P2 + P3;
            p += 4;
            n -= 4;
        }
        while (n > 0) {
            h ^= (*p) * P5;
            h = rotl(h, 11) * P1;
            ++p;
            --n;
        }
        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        return h;
    }

private:
    static constexpr uint64_t P1 = 11400714785074694791ULL;
    static constexpr uint64_t P2 = 14029467366897019727ULL;
    static constexpr uint64_t P3 = 1609587929392839161ULL;
    static constexpr uint64_t P4 = 9650029242287828579ULL;
    static constexpr uint64_t P5 = 2870177450012600261ULL;
    static uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
    static uint64_t read64(const uint8_t * p) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }
    static uint64_t round(uint64_t acc, uint64_t input) {
        acc += input * P2;
        acc = rotl(acc, 31);
        return acc * P1;
    }
    static uint64_t merge(uint64_t acc, uint64_t v) {
        acc ^= round(0, v);
        return acc * P1 + P4;
    }
    void stripe(const uint8_t * p) {
        v_[0] = round(v_[0], read64(p));
        v_[1] = round(v_[1], read64(p + 8));
        v_[2] = round(v_[2], read64(p + 16));
        v_[3] = round(v_[3], read64(p + 24));
    }
    uint64_t v_[4];
    uint8_t buf_[32];
    size_t buf_len_ = 0;
    uint64_t total_ = 0;
};

// Sequential file I/O that feeds every byte through the checksum.
struct HashedWriter {
    FILE * f;
    Checksum64 sum;
    bool ok = true;
    void write(const void * p, size_t n) {
        if (!ok || n == 0) return;
        ok = std::fwrite(p, 1, n, f) == n;
        sum.update(p, n);
    }
};

struct HashedReader {
    FILE * f;
    Checksum64 sum;
    bool read(void * p, size_t n) {
        if (n == 0) return true;
        if (std::fread(p, 1, n, f) != n) return false;
        sum.update(p, n);
        return true;
    }
};
}  // namespace

bool disk_cache_digest_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LUCE_DISK_CACHE_DIGEST");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

uint64_t snapshot_state_digest(const ModelBackend::SnapshotRef & ref,
                               int * n_tensors, uint64_t * n_bytes) {
    Checksum64 sum;
    int tensors = 0;
    uint64_t bytes = 0;
    const int64_t pos = ref.cur_pos;
    const int64_t tok = ref.last_tok;
    sum.update(&pos, sizeof(pos));
    sum.update(&tok, sizeof(tok));
    std::vector<uint8_t> tmp;
    if (ref.ctx) {
        for (ggml_tensor * t = ggml_get_first_tensor(ref.ctx); t;
             t = ggml_get_next_tensor(ref.ctx, t)) {
            const size_t nb = ggml_nbytes(t);
            const int32_t type = (int32_t)t->type;
            sum.update(t->name, std::strlen(t->name));
            sum.update(&type, sizeof(type));
            sum.update(t->ne, sizeof(t->ne));
            if (t->buffer && nb > 0) {
                if (ggml_backend_buffer_is_host(t->buffer)) {
                    sum.update(t->data, nb);
                } else {
                    const size_t chunk = 64u << 20;
                    tmp.resize(std::min(nb, chunk));
                    for (size_t off = 0; off < nb; off += chunk) {
                        const size_t n = std::min(chunk, nb - off);
                        ggml_backend_tensor_get(t, tmp.data(), off, n);
                        sum.update(tmp.data(), n);
                    }
                }
            }
            ++tensors;
            bytes += nb;
        }
    }
    if (n_tensors) *n_tensors = tensors;
    if (n_bytes) *n_bytes = bytes;
    return sum.digest();
}

// ─── Header (de)serialization ───────────────────────────────────────────

static void serialize_header(const DiskCacheHeader & hdr,
                             uint8_t raw[DISK_CACHE_HEADER_SIZE]) {
    std::memset(raw, 0, DISK_CACHE_HEADER_SIZE);
    std::memcpy(raw + 0,  hdr.magic, 4);
    std::memcpy(raw + 4,  &hdr.version, 4);
    std::memcpy(raw + 8,  hdr.layout_id, 16);
    std::memcpy(raw + 24, &hdr.cur_pos, 4);
    std::memcpy(raw + 28, &hdr.n_tensors, 4);
    std::memcpy(raw + 32, &hdr.token_count, 4);
    std::memcpy(raw + 36, hdr.token_hash, 16);
    std::memcpy(raw + 52, &hdr.payload_bytes, 8);
    std::memcpy(raw + 60, &hdr.created_at, 8);
    std::memcpy(raw + DISK_CACHE_LAST_USED_OFFSET, &hdr.last_used, 8);
    const uint32_t last_tok = (uint32_t)hdr.last_tok;
    std::memcpy(raw + 76, &last_tok, 4);
    std::memcpy(raw + 80, hdr.identity_salt, 16);
}

static void parse_header(const uint8_t raw[DISK_CACHE_HEADER_SIZE],
                         DiskCacheHeader & hdr) {
    std::memcpy(hdr.magic,          raw + 0, 4);
    std::memcpy(&hdr.version,       raw + 4, 4);
    std::memcpy(hdr.layout_id,      raw + 8, 16);
    std::memcpy(&hdr.cur_pos,       raw + 24, 4);
    std::memcpy(&hdr.n_tensors,     raw + 28, 4);
    std::memcpy(&hdr.token_count,   raw + 32, 4);
    std::memcpy(hdr.token_hash,     raw + 36, 16);
    std::memcpy(&hdr.payload_bytes, raw + 52, 8);
    std::memcpy(&hdr.created_at,    raw + 60, 8);
    std::memcpy(&hdr.last_used,     raw + DISK_CACHE_LAST_USED_OFFSET, 8);
    uint32_t last_tok = 0;
    std::memcpy(&last_tok,          raw + 76, 4);
    hdr.last_tok = (int32_t)last_tok;
    std::memcpy(hdr.identity_salt,  raw + 80, 16);
}

// The checksum covers the header with last_used zeroed: a hit rewrites
// that field in place.
static void hash_header(Checksum64 & sum, const uint8_t raw[DISK_CACHE_HEADER_SIZE]) {
    uint8_t copy[DISK_CACHE_HEADER_SIZE];
    std::memcpy(copy, raw, DISK_CACHE_HEADER_SIZE);
    std::memset(copy + DISK_CACHE_LAST_USED_OFFSET, 0, 8);
    sum.update(copy, DISK_CACHE_HEADER_SIZE);
}

// Flush a written file to stable storage.
static bool sync_file(FILE * f) {
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    return ::fdatasync(fileno(f)) == 0;
#endif
}

// Make a rename inside `dir` durable (POSIX; a no-op elsewhere).
static bool sync_directory(const std::string &dir) {
#if !defined(_WIN32)
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        return false;
    const bool ok = ::fsync(fd) == 0;
    const int error = errno;
    ::close(fd);
    errno = error;
    return ok;
#else
    (void)dir;
    return true;
#endif
}

static double mib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

// Check file metadata without constructing a GGML tensor: removed types have
// zero block sizes, and ggml_new_tensor/ggml_row_size assume valid dimensions.
static bool valid_tensor_metadata(uint32_t type, const int64_t ne[4], uint64_t nbytes) {
    if (type >= GGML_TYPE_COUNT) return false;
    const auto tensor_type = (ggml_type)type;
    const int64_t block = ggml_blck_size(tensor_type);
    const size_t width = ggml_type_size(tensor_type);
    if (block <= 0 || width == 0 || ne[0] < 0 || ne[0] % block != 0) return false;
    // ggml_row_size multiplies by width before dividing by the block size.
    if ((uint64_t)ne[0] > SIZE_MAX / width) return false;
    uint64_t bytes = width * (uint64_t)ne[0] / (uint64_t)block;
    uint64_t elements = (uint64_t)ne[0];
    for (int d = 1; d < 4; ++d) {
        if (ne[d] < 0) return false;
        const uint64_t dim = (uint64_t)ne[d];
        if (dim && (bytes > SIZE_MAX / dim || elements > INT64_MAX / dim)) return false;
        bytes *= dim;
        elements *= dim;
    }
    return bytes == nbytes && bytes <= SIZE_MAX - GGML_MEM_ALIGN;
}

// ─── Construction ───────────────────────────────────────────────────────

DiskPrefixCache::DiskPrefixCache(const DiskCacheConfig & cfg, ModelBackend & backend)
    : config_(cfg), backend_(backend) {}

DiskPrefixCache::~DiskPrefixCache() {
    if (writer_.joinable()) {
        drain();
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_writer_ = true;
        }
        writer_cv_.notify_all();
        writer_.join();
    }
#if defined(_WIN32)
    if (lock_handle_) CloseHandle(lock_handle_);
#else
    if (lock_fd_ >= 0) ::close(lock_fd_);
#endif
}

uint64_t DiskPrefixCache::now() const {
    return clock_ ? clock_() : now_unix();
}

static bool has_suffix(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

struct CloseFile {
    void operator()(FILE *file) const {
        if (file)
            std::fclose(file);
    }
};

struct DiskManifest {
    DiskCacheHeader header{};
    std::vector<DiskTensorEntry> tensors;
    std::vector<int32_t> tokens;
    std::string aux;
    std::vector<DiskKvBlockRef> blocks;
    ServingProfile profile = ServingProfile::full;
    uint64_t file_size = 0;
};

// Parse and authenticate the entire small manifest before allocating model
// buffers. Tensor payload stays in independently authenticated block objects.
static bool read_manifest(const std::string &path, DiskManifest &out, const char *&why) {
    std::error_code ec;
    uint64_t size = fs::file_size(path, ec);
    if (ec || size < DISK_CACHE_HEADER_SIZE + DISK_CACHE_CHECKSUM_SIZE || size > (256u << 20)) {
        why = "manifest size";
        return false;
    }
    FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) {
        why = "unreadable";
        return false;
    }
    std::unique_ptr<FILE, CloseFile> close(file);
    HashedReader r{file, {}};
    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    if (std::fread(raw, 1, sizeof(raw), file) != sizeof(raw)) {
        why = "header";
        return false;
    }
    hash_header(r.sum, raw);
    parse_header(raw, out.header);
    const auto &h = out.header;
    if (std::memcmp(h.magic, "DKVC", 4) || h.version != DISK_CACHE_VERSION) {
        why = "old or unknown version";
        return false;
    }
    if (!h.cur_pos || h.cur_pos > h.token_count || h.cur_pos > INT_MAX || !h.n_tensors ||
        h.n_tensors > 4096 || h.token_count > size / 4) {
        why = "header bounds";
        return false;
    }
    uint64_t payload = 0;
    out.tensors.clear();
    out.blocks.clear();
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        DiskTensorEntry ent{};
        uint16_t name_len = 0;
        uint64_t nbytes = 0;
        char name[GGML_MAX_NAME]{};
        if (!r.read(&name_len, 2) || name_len >= GGML_MAX_NAME || !r.read(name, name_len) ||
            std::memchr(name, 0, name_len) || !r.read(&ent.type, 4)) {
            why = "tensor name/type";
            return false;
        }
        for (auto &dim : ent.ne)
            if (!r.read(&dim, 8)) {
                why = "tensor shape";
                return false;
            }
        if (!r.read(&nbytes, 8) || !valid_tensor_metadata(ent.type, ent.ne, nbytes) ||
            payload > h.payload_bytes || nbytes > h.payload_bytes - payload) {
            why = "tensor metadata";
            return false;
        }
        ent.name = name;
        ent.nbytes = size_t(nbytes);
        payload += nbytes;
        out.tensors.push_back(std::move(ent));
    }
    if (payload != h.payload_bytes) {
        why = "payload size";
        return false;
    }
    out.tokens.resize(h.token_count);
    if (!r.read(out.tokens.data(), out.tokens.size() * sizeof(int32_t))) {
        why = "tokens";
        return false;
    }
    bool profile_found = false;
    for (auto profile :
         {ServingProfile::full, ServingProfile::fast_1bit, ServingProfile::fast_2bit}) {
        auto hash = hash_prefix(out.tokens.data(), int(out.tokens.size()), profile);
        if (!std::memcmp(hash.data(), h.token_hash, hash.size())) {
            out.profile = profile;
            profile_found = true;
            break;
        }
    }
    if (!profile_found) {
        why = "token/profile hash";
        return false;
    }
    uint32_t aux_size = 0;
    if (!r.read(&aux_size, 4) || aux_size > (64u << 20) || aux_size > size) {
        why = "aux size";
        return false;
    }
    out.aux.resize(aux_size);
    if (!r.read(out.aux.data(), aux_size)) {
        why = "aux";
        return false;
    }
    for (const auto &ent : out.tensors) {
        uint32_t count = 0;
        const uint64_t expected =
            (ent.nbytes + DISK_CACHE_BLOCK_BYTES - 1) / DISK_CACHE_BLOCK_BYTES;
        if (!r.read(&count, 4) || count != expected || count > size / 68) {
            why = "block count";
            return false;
        }
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < count; ++i) {
            char id[64];
            uint32_t n = 0;
            if (!r.read(id, sizeof(id)) || !r.read(&n, 4)) {
                why = "block reference";
                return false;
            }
            DiskKvBlockRef ref{std::string(id, sizeof(id)), n};
            const uint64_t expected_bytes =
                std::min<uint64_t>(DISK_CACHE_BLOCK_BYTES, ent.nbytes - bytes);
            if (ref.id.find_first_not_of("0123456789abcdef") != std::string::npos ||
                n != expected_bytes) {
                why = "block reference bounds";
                return false;
            }
            bytes += n;
            out.blocks.push_back(std::move(ref));
        }
        if (bytes != ent.nbytes) {
            why = "block bytes";
            return false;
        }
    }
    uint64_t checksum = 0;
    if (std::fread(&checksum, 1, sizeof(checksum), file) != sizeof(checksum) ||
        std::fgetc(file) != EOF || checksum != r.sum.digest()) {
        why = "manifest checksum";
        return false;
    }
    out.file_size = size;
    return true;
}

// ─── Initialization ─────────────────────────────────────────────────────

bool DiskPrefixCache::init() {
    if (disabled()) return true;
    if (!mkdir_p(config_.cache_dir)) {
        std::fprintf(stderr, "[disk-cache] disabled: failed to create dir: %s\n",
                     config_.cache_dir.c_str());
        // No writer was started. Leaving the cache enabled would queue
        // payloads forever and block serving once backpressure is reached.
        config_.cache_dir.clear();
        return false;
    }
    const std::string lock_path = config_.cache_dir + "/.lock";
#if defined(_WIN32)
    // A share-mode-zero handle excludes every other server before scanning
    // temporaries or enforcing the budget, just like flock on POSIX.
    lock_handle_ = CreateFileW(fs::path(lock_path).c_str(), GENERIC_READ | GENERIC_WRITE,
                              0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    const bool locked = lock_handle_ != INVALID_HANDLE_VALUE;
    if (!locked) lock_handle_ = nullptr;
#else
    lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    const bool locked = lock_fd_ >= 0 && ::flock(lock_fd_, LOCK_EX | LOCK_NB) == 0;
#endif
    if (!locked) {
        std::fprintf(stderr,
                     "[disk-cache] disabled: cannot lock %s (in use or not writable) "
                     "(pass --kv-cache-dir <other dir> to give this one its own)\n",
                     config_.cache_dir.c_str());
#if !defined(_WIN32)
        if (lock_fd_ >= 0) ::close(lock_fd_);
        lock_fd_ = -1;
#endif
        config_.cache_dir.clear();
        return true;
    }
    try {
        blocks_ = std::make_unique<DiskKvBlockStore>(config_.cache_dir + "/objects");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[disk-cache] disabled: %s\n", e.what());
        config_.cache_dir.clear();
        return false;
    }
    space_sample_=query_disk_space();
    std::lock_guard<std::mutex> lock(mu_);
    try {
        scan_all();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[disk-cache] disabled during scan: %s\n", e.what());
        config_.cache_dir.clear();
        return false;
    }
    // Budget and TTL hold from the first moment, before any request.
    expire_locked();
    make_room_locked(0);
    // Restore into the layout this identity used most recently; learn_layout
    // confirms it against the live model before anything is written.
    const DiskEntry * best = nullptr;
    for (const auto & e : entries_) {
        if (e.own_salt && (!best || e.last_used > best->last_used)) best = &e;
    }
    if (best) {
        layout_id_ = best->layout_id;
        layout_known_ = true;
        layout_from_disk_ = true;
        layout_dir_ = config_.cache_dir + "/" + hex(layout_id_.data(), 16);
    }
    std::fprintf(stderr,
                 "[disk-cache] initialized dir=%s budget=%.1f GB (configured %.1f GB) "
                 "ttl=%s files=%zu used=%.1f MB layout=%s\n",
                 config_.cache_dir.c_str(),
                 (double)effective_budget_ / (1024.0 * 1024.0 * 1024.0),
                 (double)config_.budget_bytes / (1024.0 * 1024.0 * 1024.0),
                 config_.ttl_seconds
                     ? (std::to_string(config_.ttl_seconds) + "s").c_str()
                     : "never",
                 entries_.size(), mib(total_bytes_),
                 layout_known_ ? hex(layout_id_.data(), 16).c_str() : "pending");
    if (!writer_.joinable()) writer_ = std::thread([this] { writer_loop(); });
    return true;
}

// ─── Layout fingerprint ─────────────────────────────────────────────────

std::array<uint8_t, 16> DiskPrefixCache::layout_of(ggml_context * ctx) const {
    // Collect tensor metadata sorted by name for deterministic fingerprint.
    struct TInfo { std::string name; uint32_t type; int64_t ne[4]; };
    std::vector<TInfo> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        TInfo ti;
        ti.name = t->name;
        ti.type = (uint32_t)t->type;
        ti.ne[0] = t->ne[0];
        ti.ne[1] = 1;  // normalize sequence-length dimension
        ti.ne[2] = t->ne[2];
        ti.ne[3] = t->ne[3];
        tensors.push_back(std::move(ti));
    }
    std::sort(tensors.begin(), tensors.end(), [](const TInfo & a, const TInfo & b) {
        return a.name < b.name;
    });
    // Build a single buffer and hash it.
    // Prepend identity_salt_ so that config/model differences (model file,
    // KV types, max_ctx, chat_template) rotate the layout_id independently of
    // tensor structure. All-zero salt (the default) is back-compatible.
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), identity_salt_.begin(), identity_salt_.end());
    for (const auto & ti : tensors) {
        buf.insert(buf.end(), ti.name.begin(), ti.name.end());
        buf.insert(buf.end(), (uint8_t *)&ti.type, (uint8_t *)&ti.type + 4);
        buf.insert(buf.end(), (uint8_t *)ti.ne, (uint8_t *)ti.ne + 32);
    }
    uint8_t digest[20];
    sha1_hash(buf.data(), buf.size(), digest);
    std::array<uint8_t, 16> out{};
    std::memcpy(out.data(), digest, 16);
    return out;
}

void DiskPrefixCache::learn_layout_from(ggml_context * ctx) {
    const auto id = layout_of(ctx);
    std::lock_guard<std::mutex> lock(mu_);
    if (layout_known_ && !layout_from_disk_) return;  // verified from the live model
    if (layout_from_disk_ && id != layout_id_) {
        // The files stay indexed (budget/TTL) but are never restored.
        std::fprintf(stderr, "[disk-cache] layout mismatch: disk=%s model=%s — switching\n",
                     hex(layout_id_.data(), 16).c_str(), hex(id.data(), 16).c_str());
    }
    layout_id_ = id;
    layout_known_ = true;
    layout_from_disk_ = false;
    layout_dir_ = config_.cache_dir + "/" + hex(layout_id_.data(), 16);
    std::fprintf(stderr, "[disk-cache] layout learned: %s\n",
                 hex(layout_id_.data(), 16).c_str());
}

void DiskPrefixCache::learn_layout(int slot) {
    if (disabled()) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (layout_known_ && !layout_from_disk_) return;
    }
    auto *ctx=backend_.snapshot_layout_context(slot);
    if (!ctx) {
        if (backend_.snapshot_used(slot)&&!backend_.snapshot_host_export_supported()) {
            backend_snapshot_unsupported_ = true;
            std::fprintf(stderr,
                         "[disk-cache] disabled: backend snapshots are "
                         "memory-only\n");
        }
        return;
    }
    learn_layout_from(ctx);
}

// ─── Directory scanning ─────────────────────────────────────────────────

void DiskPrefixCache::scan_all() {
    entries_.clear();
    tries_.clear();
    block_uses_.clear();
    total_bytes_ = 0;
    size_t removed = 0;
    std::error_code ec;
    for (const auto &dir : fs::directory_iterator(config_.cache_dir, ec)) {
        const std::string base = dir.path().filename().string();
        std::error_code error;
        // Only cache-owned 128-bit layout directories are eligible for cleanup.
        if (base.size() != 32 || base.find_first_not_of("0123456789abcdef") != std::string::npos ||
            dir.is_symlink(error) || !dir.is_directory(error))
            continue;
        for (const auto &file : fs::directory_iterator(dir.path(), error)) {
            const std::string name = file.path().filename().string();
            if (name.size() < 32 ||
                name.substr(0, 32).find_first_not_of("0123456789abcdef") != std::string::npos)
                continue;
            if (name.size() == 40 && has_suffix(name, ".dkv.tmp")) {
                fs::remove(file.path(), error);
                ++removed;
                continue;
            }
            if (name.size() != 36 || !has_suffix(name, ".dkv") || file.is_symlink(error) ||
                !file.is_regular_file(error))
                continue;
            DiskManifest manifest;
            const char *why = "";
            bool ok = read_manifest(file.path().string(), manifest, why);
            const auto &h = manifest.header;
            if (ok && (hex(h.layout_id, 16) != base || hex(h.token_hash, 16) + ".dkv" != name)) {
                ok = false;
                why = "name does not match header";
            }
            if (!ok) {
                std::fprintf(stderr, "[disk-cache] removing %s: %s\n", file.path().c_str(), why);
                fs::remove(file.path(), error);
                ++removed;
                continue;
            }
            DiskEntry entry;
            entry.id = next_entry_id_++;
            entry.path = file.path().string();
            std::memcpy(entry.token_hash.data(), h.token_hash, 16);
            std::memcpy(entry.layout_id.data(), h.layout_id, 16);
            entry.token_count = h.token_count;
            entry.cur_pos = h.cur_pos;
            entry.last_used = h.last_used;
            entry.file_size = manifest.file_size;
            entry.profile = manifest.profile;
            entry.blocks = std::move(manifest.blocks);
            entry.own_salt = std::memcmp(h.identity_salt, identity_salt_.data(), 16) == 0;
            total_bytes_ += entry.file_size;
            add_blocks_locked(entry.blocks);
            index_key_locked(entry, manifest.tokens);
            entries_.push_back(std::move(entry));
        }
        fs::remove(dir.path(), error); // succeeds only for an empty layout
    }
    std::unordered_set<std::string> live;
    for (const auto &item : block_uses_)
        live.insert(item.first);
    auto collected = blocks_->collect(live);
    std::fprintf(stderr,
                 "[disk-cache] scanned %zu manifests, %.1f MB unique (%zu manifests, %llu orphan "
                 "blocks removed)\n",
                 entries_.size(), mib(total_bytes_), removed,
                 (unsigned long long)collected.removed_objects);
}

std::string DiskPrefixCache::trie_domain(const std::array<uint8_t, 16> &layout,
                                         ServingProfile profile) const {
    return hex(layout.data(), 16) + ":" + std::to_string(static_cast<int>(profile));
}
void DiskPrefixCache::index_key_locked(const DiskEntry &entry, const std::vector<int32_t> &key) {
    tries_[trie_domain(entry.layout_id, entry.profile)].insert(key, entry.id);
}
void DiskPrefixCache::add_blocks_locked(const std::vector<DiskKvBlockRef> &refs) {
    for (const auto &ref : refs) {
        auto &use = block_uses_[ref.id];
        if (!use.references) {
            use.bytes = ref.bytes;
            total_bytes_ += ref.bytes;
        }
        ++use.references;
    }
}
void DiskPrefixCache::remove_blocks_locked(const std::vector<DiskKvBlockRef> &refs) {
    for (const auto &ref : refs) {
        auto found = block_uses_.find(ref.id);
        if (found == block_uses_.end())
            continue;
        if (!--found->second.references) {
            total_bytes_ -= std::min<uint64_t>(total_bytes_, found->second.bytes);
            block_uses_.erase(found);
        }
    }
}
void DiskPrefixCache::collect_blocks() {
    std::lock_guard<std::mutex> io(storage_mu_);
    std::unordered_set<std::string> live;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto &item : block_uses_)
            live.insert(item.first);
        for (const auto &item : retired_blocks_)
            for (const auto &ref : item.second)
                live.insert(ref.id);
    }
    blocks_->collect(live);
}

// ─── Index maintenance ──────────────────────────────────────────────────

bool DiskPrefixCache::expired(const DiskEntry & e, uint64_t t) const {
    return config_.ttl_seconds > 0 && t > e.last_used &&
           t - e.last_used > config_.ttl_seconds;
}

void DiskPrefixCache::release_pending_locked(DiskEntry & e) {
    if (!e.pending) return;
    pending_bytes_ -= std::min<uint64_t>(pending_bytes_, e.pending->resident_bytes);
    e.pending.reset();
}

void DiskPrefixCache::touch_locked(DiskEntry &e) {
    e.last_used=now();
    if(e.pending)return; // The writer publishes the latest timestamp.
    touched_paths_[e.path]=e.last_used;
    writer_cv_.notify_one();
}

void DiskPrefixCache::remove_entry(size_t idx, const char * why) {
    DiskEntry & e = entries_[idx];
    const bool queued = e.pending != nullptr;
    std::fprintf(stderr, "[disk-cache] %s: removing %s%s (%u tokens, %.1f MB)\n",
                 why, e.path.c_str(), queued ? " (not yet written)" : "",
                 e.token_count, mib(e.file_size));
    if (queued) {
        // Not on disk yet: drop it from the queue; a write in progress
        // finds its entry gone and deletes its temporary file.
        queue_.erase(std::remove(queue_.begin(), queue_.end(), e.id), queue_.end());
        if(e.id==writing_id_) {
            // The worker still owns this payload after its index entry leaves.
            orphaned_write_bytes_ += e.pending->resident_bytes;
            e.pending.reset();
        } else release_pending_locked(e);
        ++stats_.write_cancelled;
    } else {
        if (!e.blocks.empty())
            retired_blocks_[e.path] = e.blocks;
        delete_paths_.push_back(e.path);
        touched_paths_.erase(e.path);
        writer_cv_.notify_one();
    }
    auto trie = tries_.find(trie_domain(e.layout_id, e.profile));
    if (trie != tries_.end())
        trie->second.erase(e.id);
    remove_blocks_locked(e.blocks);
    total_bytes_ -= std::min<size_t>(total_bytes_, e.file_size);
    entries_.erase(entries_.begin() + (long)idx);
    done_cv_.notify_all();
}

void DiskPrefixCache::expire_locked() {
    const uint64_t t = now();
    for (size_t i = entries_.size(); i-- > 0;) {
        if (expired(entries_[i], t)) remove_entry(i, "ttl expired");
    }
}

DiskPrefixCache::DiskSpaceSample DiskPrefixCache::query_disk_space() const {
    DiskSpaceSample sample;
    sample.reserve=config_.free_space_reserve_bytes;
    if(free_space_) {
        sample.available=free_space_();sample.known=true;
    } else {
        std::error_code error;
        const auto space=fs::space(config_.cache_dir,error);
        if(!error) {
            sample.available=uint64_t(space.available);sample.known=true;
            sample.reserve=std::max<uint64_t>(sample.reserve,
                std::min<uint64_t>(uint64_t(space.capacity)/20,16ull<<30));
        }
    }
    return sample;
}
uint64_t DiskPrefixCache::budget_locked() {
    uint64_t budget = config_.budget_bytes;
    const auto available=space_sample_.available;
    const auto reserve=space_sample_.reserve;
    const auto known=space_sample_.known;
    if (known) {
        uint64_t indexed_pending = 0;
        for (const auto &entry : entries_)
            if (entry.pending)
                indexed_pending += entry.file_size;
        const uint64_t on_disk=total_bytes_-std::min<uint64_t>(total_bytes_,indexed_pending);
        const uint64_t room = available > reserve ? available - reserve : 0;
        const uint64_t limit = on_disk + room;
        if (limit < budget) budget = limit;
    }
    const bool clamped = budget < config_.budget_bytes;
    const bool was_clamped = effective_budget_ < config_.budget_bytes;
    const uint64_t moved = budget > effective_budget_
        ? budget - effective_budget_ : effective_budget_ - budget;
    if (effective_budget_ == 0 || clamped != was_clamped ||
        (clamped && moved >= (1ull << 30))) {
        std::fprintf(stderr,
                     "[disk-cache] budget %.1f GB (configured %.1f GB, free space "
                     "%.1f GB)\n",
                     (double)budget / 1073741824.0,
                     (double)config_.budget_bytes / 1073741824.0,
                     (double)available / 1073741824.0);
    }
    effective_budget_ = budget;
    return budget;
}

uint64_t DiskPrefixCache::budget_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return effective_budget_;
}

size_t DiskPrefixCache::total_bytes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return total_bytes_;
}

size_t DiskPrefixCache::entry_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

DiskPrefixCache::Stats DiskPrefixCache::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    Stats out = stats_;
    out.pending_bytes = pending_bytes_;
    out.pending_files = 0;
    for (const auto & e : entries_) out.pending_files += e.pending ? 1 : 0;
    if(orphaned_write_bytes_)++out.pending_files;
    return out;
}

void DiskPrefixCache::make_room_locked(uint64_t incoming) {
    const uint64_t budget = budget_locked();
    while (!entries_.empty() && (uint64_t)total_bytes_ + incoming > budget) {
        size_t lru = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].last_used < entries_[lru].last_used) lru = i;
        }
        remove_entry(lru, "budget (lru)");
    }
}

// ─── Lookup ─────────────────────────────────────────────────────────────

OwnedSnapshot DiskPrefixCache::load(const std::vector<int32_t> & prompt_ids, bool *retry_out,
                                    ServingProfile profile) {
    if(retry_out)*retry_out=false;
    if (disabled()) return {};
    const PrefixHash hash = hash_prefix(prompt_ids.data(), (int)prompt_ids.size(), profile);
    std::shared_ptr<PendingWrite> pending;
    std::string path;
    uint64_t id = 0;
    uint32_t cur_pos = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!layout_known_) return {};
        const int idx = find_entry(hash);
        if (idx < 0) return {};
        if (expired(entries_[(size_t)idx], now())) {
            remove_entry((size_t)idx, "ttl expired");
            return {};
        }
        const DiskEntry & e = entries_[(size_t)idx];
        id = e.id;
        pending = e.pending;
        path = e.path;
        cur_pos = e.cur_pos;
    }
    OwnedSnapshot out;
    bool retry=false;
    const auto t_read = std::chrono::steady_clock::now();
    if (pending) {
        // Still queued for the writer: copy it from memory. The shared
        // pointer keeps it alive even if the write finishes meanwhile.
        if (pending->key != prompt_ids || pending->profile != profile) return {};
        try {
            out=OwnedSnapshot::clone_to_host(pending->snap.ctx(),pending->snap.cur_pos(),
                pending->snap.last_tok(),[this](ggml_context *ctx){return backend_.allocate_snapshot_host_buffer(ctx);});
        } catch(const std::bad_alloc &) {retry=true;}
        if(out.empty())retry=true;
    } else {
        try { out = read_file(path, prompt_ids, retry, profile); }
        catch(const std::bad_alloc &) { retry=true; }
    }
    std::lock_guard<std::mutex> lock(mu_);
    const int idx = find_entry_id(id);
    if (out.empty()) {
        if(retry) {
            ++stats_.load_deferred;
            if(retry_out)*retry_out=true;
            return {};
        }
        ++stats_.load_failures;
        // A corrupt, partial or mismatched file is never retried.
        if (idx >= 0 && !entries_[(size_t)idx].pending) {
            remove_entry((size_t)idx, "lookup failed");
        }
        return {};
    }
    std::fprintf(stderr, "[disk-cache] read %s (%u pos, %.1f MB, %.2fs)\n",
                 pending ? "pending write" : fs::path(path).filename().string().c_str(),
                 cur_pos, mib(out.bytes()),
                 std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t_read).count());
    ++stats_.loads;
    if (idx >= 0) {
        // Persist last_used in the file so LRU order and the TTL survive a
        // restart. Not fsynced: losing it in a crash only ages the entry.
        touch_locked(entries_[(size_t)idx]);
    }
    return out;
}

bool DiskPrefixCache::adopt(OwnedSnapshot snap, int slot) {
    return try_adopt(snap,slot);
}
bool DiskPrefixCache::try_adopt(OwnedSnapshot & snap, int slot, bool * retry) {
    if (retry) *retry = false;
    try {
        if (snap.empty()) return false;
        {
            // The first hit after startup confirms the layout read from disk.
            const auto id = layout_of(snap.ctx());
            std::lock_guard<std::mutex> lock(mu_);
            if (layout_from_disk_ && id != layout_id_) {
                std::fprintf(stderr,
                             "[disk-cache] adopted layout mismatch: disk=%s model=%s\n",
                             hex(layout_id_.data(), 16).c_str(),
                             hex(id.data(), 16).c_str());
                layout_id_ = id;
                layout_from_disk_ = false;
                layout_dir_ = config_.cache_dir + "/" + hex(layout_id_.data(), 16);
                return false;
            }
        }
        if (!backend_.snapshot_adopt(slot, snap.ctx(), snap.buf(), snap.cur_pos(),
                                     snap.last_tok())) {
            return false; // Caller still owns the payload.
        }
        snap.release();
        std::lock_guard<std::mutex> lock(mu_);
        layout_from_disk_ = false;
        return true;
    } catch (const std::bad_alloc &) {
        if (retry) *retry = true;
        std::lock_guard<std::mutex> lock(mu_);
        ++stats_.load_deferred;
        return false;
    }
}

bool DiskPrefixCache::lookup(const std::vector<int32_t> & prompt_ids, int slot) {
    return adopt(load(prompt_ids), slot);
}

void DiskPrefixCache::for_each_aux(
        const std::function<void(const std::string &)> & visit) {
    if (disabled()) return;
    std::vector<std::pair<uint64_t, std::string>> files;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto & e : entries_) {
            if (e.own_salt && !e.pending) files.push_back({e.last_used, e.path});
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto & file : files) {
        DiskManifest manifest;
        const char *why = "";
        bool ok = false;
        {
            std::lock_guard<std::mutex> io(storage_mu_);
            ok = read_manifest(file.second, manifest, why);
        }
        if (ok && !manifest.aux.empty())
            visit(manifest.aux);
    }
}

DiskPrefixCache::PrefixProbe DiskPrefixCache::longest_prefix(
        const std::vector<int32_t> & prompt_ids,
        const std::vector<int> * allowed_lengths, ServingProfile profile) {
    PrefixProbe out;
    if (disabled()) return out;
    std::lock_guard<std::mutex> lock(mu_);
    if (!layout_known_) return out;
    const uint64_t t = now();
    auto trie = tries_.find(trie_domain(layout_id_, profile));
    if (trie == tries_.end())
        return out;
    const auto matches = trie->second.prefixes(prompt_ids);
    for (auto match = matches.rbegin(); match != matches.rend(); ++match) {
        const int idx = find_entry_id(*match);
        if (idx < 0)
            continue;
        const auto &entry = entries_[size_t(idx)];
        if (expired(entry, t) || int(entry.token_count) < config_.min_tokens)
            continue;
        if (allowed_lengths && std::find(allowed_lengths->begin(), allowed_lengths->end(),
                                         int(entry.token_count)) == allowed_lengths->end())
            continue;
        return {int(entry.token_count), int(entry.cur_pos)};
    }
    return out;
}

int DiskPrefixCache::prune_ancestors(const std::vector<int32_t> & tokens,
                                     int keep_max, ServingProfile profile) {
    if (disabled()) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    if (!layout_known_) return 0;
    // The session's older states on disk: strict prefixes of `tokens`.
    std::vector<size_t> ancestors;
    bool head_kept = false;  // one at or below keep_max: the shared head
    size_t shallowest = SIZE_MAX;
    auto trie = tries_.find(trie_domain(layout_id_, profile));
    if (trie == tries_.end())
        return 0;
    for (auto id : trie->second.prefixes(tokens)) {
        const int index = find_entry_id(id);
        if (index < 0)
            continue;
        const size_t i = size_t(index);
        const DiskEntry &e = entries_[i];
        if (e.token_count >= tokens.size())
            continue;
        if ((int)e.token_count <= keep_max) {
            head_kept = true;
            continue;
        }
        ancestors.push_back(i);
        if (shallowest == SIZE_MAX ||
            e.token_count < entries_[shallowest].token_count) shallowest = i;
    }
    // Without a short head on disk, the shallowest ancestor stands in for
    // it (a long system/tools head other sessions restore), as the RAM
    // cache keeps its shallowest entry.
    int removed = 0;
    std::sort(ancestors.begin(), ancestors.end(), std::greater<size_t>());
    for (const size_t i : ancestors) {
        if (!head_kept && i == shallowest) continue;
        remove_entry(i, "superseded by deeper session state");
        ++removed;
    }
    return removed;
}

// ─── Save ───────────────────────────────────────────────────────────────

bool DiskPrefixCache::save_async(OwnedSnapshot snap,
                                 const std::vector<int32_t> & prompt_ids,
                                 const std::string & aux, ServingProfile profile) {
    if (disabled() || snap.empty()) return false;
    if ((int)prompt_ids.size() < config_.min_tokens) return false;
    // A file is keyed by the hash of `prompt_ids` and its execution profile;
    // a hit restores the whole snapshot. A snapshot that extends past its key would be
    // restored for any prompt sharing just the key prefix, with unverified
    // tokens in between, so such files are never written.
    if (snap.cur_pos() > (int)prompt_ids.size() || snap.cur_pos() <= 0) {
        std::fprintf(stderr,
                     "[disk-cache] skip save: snapshot pos=%d does not fit a key of "
                     "%zu tokens\n", snap.cur_pos(), prompt_ids.size());
        return false;
    }
    learn_layout_from(snap.ctx());

    uint64_t payload = 0;
    size_t table_bytes = 0;
    uint64_t reference_bytes = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(snap.ctx()); t;
         t = ggml_get_next_tensor(snap.ctx(), t)) {
        payload += ggml_nbytes(t);
        table_bytes += 2 + std::strlen(t->name) + 4 + 32 + 8;
        reference_bytes +=
            4 + 68 * ((ggml_nbytes(t) + DISK_CACHE_BLOCK_BYTES - 1) / DISK_CACHE_BLOCK_BYTES);
    }
    const uint64_t est_size = DISK_CACHE_HEADER_SIZE + table_bytes + 4ull * prompt_ids.size() + 4 +
                              aux.size() + payload + reference_bytes + DISK_CACHE_CHECKSUM_SIZE;
    const PrefixHash hash = hash_prefix(prompt_ids.data(), (int)prompt_ids.size(), profile);

    std::unique_lock<std::mutex> lock(mu_);
    // Persistence is optional. Never make the inference owner wait for a
    // slow NVMe writer, and never admit one oversized payload past the bound.
    if (est_size>config_.max_pending_bytes ||
        pending_bytes_>config_.max_pending_bytes-est_size) {
        ++stats_.backpressure_skips;
        std::fprintf(stderr,"[disk-cache] skip save: writer queue is at its host-memory bound\n");
        return false;
    }
    expire_locked();
    // Already on disk (or queued): count it as a use.
    const int existing = find_entry(hash);
    if (existing >= 0) {
        touch_locked(entries_[(size_t)existing]);
        return true;
    }
    // Only small manifest metadata is reserved before the worker hashes the
    // payload. Charging its full logical KV size here would evict the shared
    // ancestors that content-addressed storage is intended to preserve.
    const uint64_t manifest_size = est_size - payload;
    if (manifest_size > budget_locked()) {
        std::fprintf(stderr, "[disk-cache] skip save: %.1f MB exceeds budget\n",
                     mib(est_size));
        return false;
    }
    make_room_locked(manifest_size);

    auto job = std::make_shared<PendingWrite>();
    job->snap = std::move(snap);
    job->key = prompt_ids;
    job->aux = aux;
    job->profile = profile;
    job->path = make_path(hash);
    job->resident_bytes = est_size;
    job->created_at = now();
    job->layout_id = layout_id_;

    DiskEntry entry;
    entry.id          = next_entry_id_++;
    entry.path        = job->path;
    entry.token_hash  = hash;
    entry.layout_id   = layout_id_;
    entry.token_count = (uint32_t)prompt_ids.size();
    entry.cur_pos     = (uint32_t)job->snap.cur_pos();
    entry.last_used   = job->created_at;
    entry.profile = profile;
    entry.own_salt    = true;
    entry.file_size = manifest_size;
    entry.pending     = job;
    total_bytes_ += manifest_size;
    pending_bytes_ += est_size;
    queue_.push_back(entry.id);
    index_key_locked(entry, prompt_ids);
    entries_.push_back(std::move(entry));
    lock.unlock();
    writer_cv_.notify_one();
    return true;
}

bool DiskPrefixCache::save(int slot, const std::vector<int32_t> & prompt_ids,
                           const std::string & aux) {
    if (disabled()) return false;
    learn_layout(slot);
    if (disabled()) return false;
    if ((int)prompt_ids.size() < config_.min_tokens) return false;
    const int position=backend_.snapshot_cur_pos(slot);
    if(position<=0)return false;
    if (position > (int)prompt_ids.size()) {
        std::fprintf(stderr,
                     "[disk-cache] skip save: snapshot pos=%d exceeds key of "
                     "%zu tokens\n", position, prompt_ids.size());
        return false;
    }
    {
        // Already on disk: no copy needed.
        const PrefixHash hash = hash_prefix(prompt_ids.data(), (int)prompt_ids.size());
        std::lock_guard<std::mutex> lock(mu_);
        const int existing = find_entry(hash);
        if (existing >= 0) {
            touch_locked(entries_[(size_t)existing]);
            return true;
        }
    }
    return save_async(backend_.snapshot_copy_to_host(slot),
                      prompt_ids, aux);
}

// ─── Writer ─────────────────────────────────────────────────────────────

void DiskPrefixCache::writer_loop() {
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
        writer_cv_.wait(lock,[&]{return stop_writer_||!queue_.empty()||
            !delete_paths_.empty()||!touched_paths_.empty();});
        if(!delete_paths_.empty()||!touched_paths_.empty()) {
            std::string path;uint64_t timestamp=0;bool removing=!delete_paths_.empty();
            if(removing){path=std::move(delete_paths_.front());delete_paths_.pop_front();}
            else {auto item=touched_paths_.begin();path=item->first;timestamp=item->second;touched_paths_.erase(item);}
            metadata_busy_=true;
            bool unlinked = false;
            lock.unlock();
            run_worker_task("disk-cache metadata", [&] {
                std::lock_guard<std::mutex> io(storage_mu_);
                if (removing) {
                    std::error_code error;
                    fs::remove(path, error);
                    if (!error)
                        unlinked = sync_directory(fs::path(path).parent_path().string());
                } else if (FILE *file = std::fopen(path.c_str(), "r+b")) {
                    if (std::fseek(file, DISK_CACHE_LAST_USED_OFFSET, SEEK_SET) == 0)
                        write_u64(file, timestamp);
                    std::fclose(file);
                }
            });
            if (unlinked) {
                std::lock_guard<std::mutex> index(mu_);
                retired_blocks_.erase(path);
            }
            if (removing)
                run_worker_task("disk-cache collection", [&] { collect_blocks(); });
            lock.lock();metadata_busy_=false;done_cv_.notify_all();continue;
        }
        if(queue_.empty())break;
        const uint64_t id = queue_.front();
        queue_.pop_front();
        const int idx = find_entry_id(id);
        if (idx < 0 || !entries_[(size_t)idx].pending) continue;
        std::shared_ptr<PendingWrite> job = entries_[(size_t)idx].pending;
        job->last_used = entries_[(size_t)idx].last_used;
        writing_id_ = id;
        abort_write_.store(false);
        lock.unlock();
        DiskSpaceSample fresh_space;
        const bool space_ok=run_worker_task("disk-cache space probe",[&]{fresh_space=query_disk_space();});
        lock.lock();
        if(space_ok)space_sample_=fresh_space;
        make_room_locked(0);
        const bool still_owned=find_entry_id(id)>=0;
        lock.unlock();

        std::string tmp_path;
        std::string dir;
        std::vector<DiskKvBlockRef> written_refs;
        uint64_t manifest_bytes = 0;
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        int err = EIO;
        const bool completed = still_owned && run_worker_task("disk-cache writer", [&] {
            tmp_path = job->path + ".tmp";
            dir = fs::path(job->path).parent_path().string();
            if (!mkdir_p(dir) || !sync_directory(config_.cache_dir)) {
                err = errno;
                return;
            }
            ok = write_file(tmp_path, *job, written_refs);
            if (ok)
                manifest_bytes = fs::file_size(tmp_path);
            err = ok ? 0 : errno;
        });
        ok = completed && ok;

        lock.lock();
        const int before_publish=find_entry_id(id);
        const bool publish=ok&&before_publish>=0&&!abort_write_.load();
        const uint64_t timestamp=before_publish>=0?entries_[size_t(before_publish)].last_used:0;
        lock.unlock();
        // Publication and cleanup may wait on NVMe; neither holds the index
        // mutex needed by inference-side probe/enqueue/expiry operations.
        bool published=false;
        if(publish) {
            std::lock_guard<std::mutex> io(storage_mu_);
            ok=std::rename(tmp_path.c_str(),job->path.c_str())==0;
            published=ok;
            if (ok)
                ok = sync_directory(dir);
            if (!ok)
                err = errno;
            if(ok&&timestamp!=job->last_used) {
                if(FILE *file=std::fopen(job->path.c_str(),"r+b")) {
                    if(std::fseek(file,DISK_CACHE_LAST_USED_OFFSET,SEEK_SET)==0)write_u64(file,timestamp);
                    std::fclose(file);
                }
            }
        } else ok=false;
        if(!tmp_path.empty()&&(!ok||abort_write_.load()))std::remove(tmp_path.c_str());
        const bool refreshed=run_worker_task("disk-cache space refresh",[&]{fresh_space=query_disk_space();});
        lock.lock();
        if(refreshed)space_sample_=fresh_space;
        const int at=find_entry_id(id);
        if (published && (!ok || at < 0 || abort_write_.load())) {
            retired_blocks_[job->path] = written_refs;
            delete_paths_.push_back(job->path);
        }
        if (at >= 0) {
            DiskEntry & e = entries_[(size_t)at];
            if (ok && !abort_write_.load()) {
                if(e.last_used!=timestamp)touched_paths_[e.path]=e.last_used;
                const uint64_t reserved = e.file_size;
                release_pending_locked(e);
                total_bytes_ -= std::min<uint64_t>(total_bytes_, reserved);
                e.file_size = manifest_bytes;
                total_bytes_ += manifest_bytes;
                const uint64_t before_blocks = total_bytes_;
                e.blocks = std::move(written_refs);
                add_blocks_locked(e.blocks);
                ++stats_.writes;
                stats_.write_bytes += manifest_bytes + total_bytes_ - before_blocks;
                std::fprintf(stderr,
                             "[disk-cache] wrote %s (%u tokens, %u pos, %.1f MB, %.2fs)\n",
                             e.path.c_str(),
                             e.token_count, e.cur_pos, mib(e.file_size),
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0).count());
            } else {
                ++stats_.write_failures;
                std::fprintf(stderr, "[disk-cache] write failed (%s): %s\n",
                             abort_write_.load() ? "time limit" : std::strerror(err),
                             e.path.c_str());
                remove_entry((size_t)at, "write failed");
            }
        }
        make_room_locked(0); // published manifest + unique block accounting
        job.reset();  // frees the payload unless a lookup still copies it
        pending_bytes_-=std::min(pending_bytes_,orphaned_write_bytes_);
        orphaned_write_bytes_=0;
        // Failed/cancelled writes may leave unpublished objects. Collection
        // runs with the index mutex released and serialized against readers.
        lock.unlock();
        if (!ok || at < 0)
            run_worker_task("disk-cache collection", [&] { collect_blocks(); });
        lock.lock();
        writing_id_ = 0;
        done_cv_.notify_all();
    }
}

DiskPrefixCache::DrainResult DiskPrefixCache::drain(double max_seconds) {
    DrainResult out;
    if (!writer_.joinable()) return out;
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mu_);
    const uint64_t files0 = stats_.writes;
    const uint64_t bytes0 = stats_.write_bytes;
    const auto idle = [&] { return queue_.empty() && writing_id_ == 0 &&
        delete_paths_.empty() && touched_paths_.empty() && !metadata_busy_; };
    if (max_seconds < 0) {
        done_cv_.wait(lock, idle);
    } else if (!done_cv_.wait_until(
                   lock, t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(max_seconds)),
                   idle)) {
        out.cancelled = queue_.size() + (writing_id_ != 0 ? 1 : 0);
        while (!queue_.empty()) {
            const int idx = find_entry_id(queue_.front());
            if (idx >= 0) {
                remove_entry((size_t)idx, "flush time limit");
            } else {
                queue_.pop_front();
            }
        }
        abort_write_.store(true);
        done_cv_.wait(lock, idle);
    }
    out.files = stats_.writes - files0;
    out.bytes = stats_.write_bytes - bytes0;
    out.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    return out;
}

// ─── Continued checkpoints ──────────────────────────────────────────────

bool DiskPrefixCache::maybe_store_continued(int slot,
                                            const std::vector<int32_t> & all_tokens,
                                            int cur_pos) {
    if (disabled()) return false;
    if (cur_pos < config_.min_tokens) return false;
    const int interval = config_.continued_interval;
    if (interval <= 0) return false;

    // The interval only paces the checkpoints: fire once each time cur_pos
    // crosses a new multiple of it. The file itself is keyed by the full
    // token prefix the snapshot covers (cur_pos tokens), so a hit can only
    // come from a prompt that actually contains everything in the snapshot.
    int target = (cur_pos / interval) * interval;
    if (target <= continued_last_store_pos_) return false;
    if (target < config_.min_tokens) return false;
    if (cur_pos > (int)all_tokens.size()) return false;

    std::vector<int32_t> prefix(all_tokens.begin(), all_tokens.begin() + cur_pos);
    bool ok = save(slot, prefix);
    if (ok) {
        continued_last_store_pos_ = target;
        std::fprintf(stderr, "[disk-cache] continued checkpoint at %d tokens\n", cur_pos);
    }
    return ok;
}

// ─── Cold prefix boundary ───────────────────────────────────────────────

int DiskPrefixCache::cold_prefix_boundary(const std::vector<int32_t> & prompt_ids,
                                          const std::vector<int> & boundaries) {
    if (disabled()) return 0;
    const int prompt_len = (int)prompt_ids.size();
    if (prompt_len <= config_.cold_max_tokens) return 0;
    if (boundaries.empty()) return 0;

    // Find the last turn boundary <= cold_max_tokens.
    int best = 0;
    for (int b : boundaries) {
        if (b <= config_.cold_max_tokens && b >= config_.min_tokens) {
            best = b;
        }
    }
    if (best == 0) return 0;

    // Check if we already have a disk entry covering this prefix.
    PrefixHash hash = hash_prefix(prompt_ids.data(), best);
    std::lock_guard<std::mutex> lock(mu_);
    if (!layout_known_) return 0;
    if (find_entry(hash) >= 0) return 0;  // already cached
    return best;
}

// ─── Helpers ────────────────────────────────────────────────────────────

std::string DiskPrefixCache::make_path(const PrefixHash & hash) const {
    return layout_dir_ + "/" + hex(hash.data(), 16) + ".dkv";
}

int DiskPrefixCache::find_entry(const PrefixHash & hash) const {
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (entries_[i].token_hash == hash &&
            entries_[i].layout_id == layout_id_) return i;
    }
    return -1;
}

int DiskPrefixCache::find_entry_id(uint64_t id) const {
    for (int i = 0; i < (int)entries_.size(); ++i) {
        if (entries_[(size_t)i].id == id) return i;
    }
    return -1;
}

// ─── File I/O: Write ────────────────────────────────────────────────────

bool DiskPrefixCache::write_file(const std::string &path, const PendingWrite &job,
                                 std::vector<DiskKvBlockRef> &refs) {
    std::lock_guard<std::mutex> io(storage_mu_);
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::unique_ptr<FILE, CloseFile> guard(f);
    ggml_context * ctx = job.snap.ctx();

    uint32_t n_tensors = 0;
    uint64_t payload_bytes = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        n_tensors++;
        payload_bytes += ggml_nbytes(t);
    }

    DiskCacheHeader hdr{};
    std::memcpy(hdr.magic, "DKVC", 4);
    hdr.version = DISK_CACHE_VERSION;
    std::memcpy(hdr.layout_id, job.layout_id.data(), 16);
    hdr.cur_pos       = (uint32_t)job.snap.cur_pos();
    hdr.n_tensors     = n_tensors;
    hdr.token_count   = (uint32_t)job.key.size();
    const PrefixHash ph = hash_prefix(job.key.data(), (int)job.key.size(), job.profile);
    std::memcpy(hdr.token_hash, ph.data(), 16);
    hdr.payload_bytes = payload_bytes;
    hdr.created_at    = job.created_at;
    hdr.last_used     = job.last_used;
    hdr.last_tok      = job.snap.last_tok();
    std::memcpy(hdr.identity_salt, identity_salt_.data(), 16);

    uint8_t raw[DISK_CACHE_HEADER_SIZE];
    serialize_header(hdr, raw);
    HashedWriter w{f, {}};
    w.ok = std::fwrite(raw, 1, sizeof(raw), f) == sizeof(raw);
    hash_header(w.sum, raw);

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); w.ok && t; t = ggml_get_next_tensor(ctx, t)) {
        const uint16_t name_len = (uint16_t)std::strlen(t->name);
        const uint32_t type = (uint32_t)t->type;
        const uint64_t nbytes = ggml_nbytes(t);
        w.write(&name_len, 2);
        w.write(t->name, name_len);
        w.write(&type, 4);
        for (int d = 0; d < 4; ++d) w.write(&t->ne[d], 8);
        w.write(&nbytes, 8);
    }
    // The exact key: a hit compares it with the prompt before restoring.
    w.write(job.key.data(), job.key.size() * sizeof(int32_t));
    const uint32_t aux_len = (uint32_t)job.aux.size();
    w.write(&aux_len, 4);
    w.write(job.aux.data(), job.aux.size());
    // Exact, stable byte chunks are shared even across branched token streams.
    // A manifest directly owns every block; it never depends on an older file.
    for (ggml_tensor *t = ggml_get_first_tensor(ctx); w.ok && t; t = ggml_get_next_tensor(ctx, t)) {
        const size_t bytes = ggml_nbytes(t);
        const uint32_t count =
            uint32_t((bytes + DISK_CACHE_BLOCK_BYTES - 1) / DISK_CACHE_BLOCK_BYTES);
        w.write(&count, 4);
        for (size_t at = 0; w.ok && at < bytes; at += DISK_CACHE_BLOCK_BYTES) {
            if (abort_write_.load(std::memory_order_relaxed)) {
                w.ok = false;
                break;
            }
            auto ref = blocks_->put(static_cast<const char *>(t->data) + at,
                                    std::min(DISK_CACHE_BLOCK_BYTES, bytes - at), false);
            const uint32_t length = uint32_t(ref.bytes);
            w.write(ref.id.data(), 64);
            w.write(&length, 4);
            refs.push_back(std::move(ref));
        }
    }
    // Publish block directory entries durably before any manifest can name them.
    if (w.ok)
        blocks_->sync();
    const uint64_t digest = w.sum.digest();
    bool ok = w.ok && std::fwrite(&digest, 1, 8, f) == 8;
    // Durable before the rename publishes it.
    ok = ok && std::fflush(f) == 0 && sync_file(f);
    ok = (std::fclose(guard.release()) == 0) && ok;
    return ok;
}

// ─── File I/O: Read ─────────────────────────────────────────────────────

OwnedSnapshot DiskPrefixCache::read_file(const std::string &path,
                                         const std::vector<int32_t> &prompt_ids, bool &retry,
                                         ServingProfile profile) {
    std::array<uint8_t, 16> layout;
    {
        std::lock_guard<std::mutex> lock(mu_);
        layout = layout_id_;
    }
    std::lock_guard<std::mutex> io(storage_mu_);
    DiskManifest manifest;
    const char *reason = "";
    auto fail = [&](const char *why) {
        std::fprintf(stderr, "[disk-cache] rejecting %s: %s\n", path.c_str(), why);
        return OwnedSnapshot{};
    };
    errno = 0;
    if (!read_manifest(path, manifest, reason)) {
        if (std::strcmp(reason, "unreadable") == 0 &&
            (errno == ENOMEM || errno == EMFILE || errno == ENFILE || errno == EAGAIN ||
             errno == EINTR))
            retry = true;
        return fail(reason);
    }
    const auto &hdr = manifest.header;
    if (std::memcmp(hdr.layout_id, layout.data(), 16) ||
        std::memcmp(hdr.identity_salt, identity_salt_.data(), 16) || manifest.profile != profile ||
        manifest.tokens != prompt_ids)
        return fail("identity/key mismatch");
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (size_t)(manifest.header.n_tensors + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {retry=true;return fail("metadata allocation deferred");}
    for (const auto &ent : manifest.tensors) {
        ggml_tensor * t = ggml_new_tensor(ctx, (ggml_type)ent.type, 4, ent.ne);
        if (!t || ggml_nbytes(t) != ent.nbytes) {
            ggml_free(ctx);
            return fail("tensor size");
        }
        ggml_set_name(t, ent.name.c_str());
    }
    // Host buffer from the CPU buffer type: no backend object to keep alive;
    // the adopting backend frees the buffer in snapshot_free().
    ggml_backend_buffer_t buf=nullptr;
    try { buf=backend_.allocate_snapshot_host_buffer(ctx); }
    catch(const std::bad_alloc &) { retry=true; }
    catch(...) {ggml_free(ctx);throw;}
    if (!buf) {
        ggml_free(ctx);retry=true;
        return fail("host-buffer admission deferred");
    }
    OwnedSnapshot out(ctx, buf, int(hdr.cur_pos), hdr.last_tok);
    size_t block_index = 0;
    try {
        for (ggml_tensor *t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            const size_t bytes = ggml_nbytes(t);
            for (size_t at = 0; at < bytes; at += DISK_CACHE_BLOCK_BYTES) {
                auto block = blocks_->read(manifest.blocks.at(block_index++));
                std::memcpy(static_cast<char *>(t->data) + at, block.data(), block.size());
            }
        }
    } catch (const std::bad_alloc &) {
        retry = true;
        return {};
    } catch (const std::exception &error) {
        return fail(error.what());
    }
    return out;
}

}  // namespace luce::common
