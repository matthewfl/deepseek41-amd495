#include "disk_kv_block_store.h"

#include <openssl/sha.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace luce::common {
namespace {
namespace fs = std::filesystem;
struct Fd {
    int n;
    explicit Fd(int value) : n(value) {}
    ~Fd() {
        if (n >= 0)
            ::close(n);
    }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
};
[[noreturn]] void fail(const std::string &what) {
    throw std::runtime_error("disk KV blocks: " + what + ": " + std::strerror(errno));
}
bool valid_id(const std::string &id) {
    return id.size() == 64 && id.find_first_not_of("0123456789abcdef") == std::string::npos;
}
std::string digest(const void *data, size_t bytes) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> hash{};
    if (!SHA256(static_cast<const unsigned char *>(data), bytes, hash.data()))
        throw std::runtime_error("disk KV blocks: SHA256 failed");
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto c : hash) {
        result.push_back(hex[c >> 4]);
        result.push_back(hex[c & 15]);
    }
    return result;
}
void sync_directory(const std::string &path) {
    Fd fd(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (fd.n < 0 || ::fsync(fd.n) != 0)
        fail("sync directory");
}
std::string object_name(const std::string &id) { return id + ".blk"; }
bool object_id(const std::string &name, std::string &id) {
    if (name.size() != 68 || name.substr(64) != ".blk")
        return false;
    id = name.substr(0, 64);
    return valid_id(id);
}
} // namespace
DiskKvBlockStore::DiskKvBlockStore(std::string root) {
    if (root.empty())
        throw std::runtime_error("disk KV blocks: empty root");
    fs::create_directories(root);
    directory_ = (fs::path(root) / "blocks").string();
    if (fs::create_directory(directory_))
        sync_directory(root);
}
std::vector<uint8_t> DiskKvBlockStore::read(const DiskKvBlockRef &ref) const {
    if (!valid_id(ref.id) || ref.bytes > std::numeric_limits<size_t>::max())
        throw std::runtime_error("disk KV blocks: invalid reference");
    std::string path = (fs::path(directory_) / object_name(ref.id)).string();
    Fd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (fd.n < 0)
        fail("open object");
    // Seek first, before allocating, so malformed manifest sizes cannot cause a
    // giant allocation for a short or absent object.
    auto length = ::lseek(fd.n, 0, SEEK_END);
    if (length < 0 || static_cast<uint64_t>(length) != ref.bytes || ::lseek(fd.n, 0, SEEK_SET) < 0)
        throw std::runtime_error("disk KV blocks: object length mismatch");
    std::vector<uint8_t> result(static_cast<size_t>(ref.bytes));
    size_t done = 0;
    while (done < result.size()) {
        ssize_t n = ::read(fd.n, result.data() + done, result.size() - done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("disk KV blocks: truncated object");
        done += static_cast<size_t>(n);
    }
    if (digest(result.data(), result.size()) != ref.id)
        throw std::runtime_error("disk KV blocks: object digest mismatch");
    return result;
}
void DiskKvBlockStore::sync() const { sync_directory(directory_); }
DiskKvBlockRef DiskKvBlockStore::put(const void *data, size_t bytes, bool sync_dir) {
    if (bytes && !data)
        throw std::runtime_error("disk KV blocks: null input");
    DiskKvBlockRef ref{digest(data, bytes), bytes};
    std::string path = (fs::path(directory_) / object_name(ref.id)).string();
    if (fs::exists(path)) {
        try {
            (void)read(ref);
            if (sync_dir)
                sync();
            return ref;
        } catch (const std::runtime_error &) { /* replace corrupt object atomically */
        }
    }
    std::string temporary;
    int raw = -1;
    do {
        temporary =
            path + ".tmp-" + std::to_string(::getpid()) + "-" + std::to_string(++temp_sequence_);
        raw = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    } while (raw < 0 && errno == EEXIST);
    if (raw < 0)
        fail("create temporary object");
    Fd fd(raw);
    try {
        size_t done = 0;
        while (done < bytes) {
            ssize_t n = ::write(fd.n, static_cast<const uint8_t *>(data) + done, bytes - done);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                fail("write object");
            done += static_cast<size_t>(n);
        }
        if (::fdatasync(fd.n) != 0)
            fail("sync object");
        if (::rename(temporary.c_str(), path.c_str()) != 0)
            fail("publish object");
        if (sync_dir)
            sync();
    } catch (...) {
        ::unlink(temporary.c_str());
        throw;
    }
    return ref;
}
DiskKvBlockCollection DiskKvBlockStore::collect(const std::unordered_set<std::string> &live_ids) {
    for (const auto &id : live_ids)
        if (!valid_id(id))
            throw std::runtime_error("disk KV blocks: invalid live reference");
    DiskKvBlockCollection stats;
    for (const auto &entry : fs::directory_iterator(directory_)) {
        if (!entry.is_regular_file())
            continue;
        auto name = entry.path().filename().string();
        std::string id;
        bool object = object_id(name, id);
        bool temporary =
            name.size() > 73 && name.substr(64, 9) == ".blk.tmp-" && valid_id(name.substr(0, 64));
        if (!object && !temporary)
            continue;
        uint64_t bytes = entry.file_size();
        if (object && live_ids.count(id)) {
            stats.live_bytes += bytes;
            continue;
        }
        fs::remove(entry.path());
        ++stats.removed_objects;
        stats.removed_bytes += bytes;
    }
    if (stats.removed_objects)
        sync_directory(directory_);
    return stats;
}
uint64_t DiskKvBlockStore::bytes_on_disk() const {
    uint64_t result = 0;
    for (const auto &entry : fs::directory_iterator(directory_)) {
        std::string id;
        if (entry.is_regular_file() && object_id(entry.path().filename().string(), id))
            result += entry.file_size();
    }
    return result;
}
} // namespace luce::common
