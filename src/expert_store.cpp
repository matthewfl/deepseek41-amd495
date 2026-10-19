#include "ds41/expert_store.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <mutex>
#include <openssl/evp.h>
#include <sqlite3.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace ds41 {
namespace {
[[noreturn]] void fail(const std::string &text) {
  throw std::runtime_error(text);
}
struct DbClose {
  void operator()(sqlite3 *p) const {
    if (p)
      sqlite3_close(p);
  }
};
struct StmtClose {
  void operator()(sqlite3_stmt *p) const {
    if (p)
      sqlite3_finalize(p);
  }
};
using Statement = std::unique_ptr<sqlite3_stmt, StmtClose>;
Statement prepare(sqlite3 *db, const char *sql) {
  sqlite3_stmt *stmt = nullptr;
  if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
    fail(sqlite3_errmsg(db));
  return Statement(stmt);
}
std::string text(sqlite3_stmt *s, int col) {
  const auto *value = sqlite3_column_text(s, col);
  if (!value)
    fail("null catalog text field");
  return reinterpret_cast<const char *>(value);
}
std::uint64_t integer(sqlite3_stmt *s, int col) {
  if (sqlite3_column_type(s, col) != SQLITE_INTEGER)
    fail("non-integer catalog field");
  const auto value = sqlite3_column_int64(s, col);
  if (value < 0)
    fail("negative catalog offset/size");
  return static_cast<std::uint64_t>(value);
}
std::string metadata(sqlite3 *db, const char *key) {
  auto s = prepare(db, "SELECT value FROM metadata WHERE key=?");
  sqlite3_bind_text(s.get(), 1, key, -1, SQLITE_STATIC);
  if (sqlite3_step(s.get()) != SQLITE_ROW)
    fail(std::string("missing catalog metadata: ") + key);
  return text(s.get(), 0);
}
struct Fd {
  int value{-1};
  explicit Fd(int fd) : value(fd) {}
  ~Fd() {
    if (value >= 0)
      ::close(value);
  }
};
void read_exact(int fd, void *out, std::size_t bytes, std::uint64_t offset,
                std::stop_token stop = {}) {
  auto *dst = static_cast<std::byte *>(out);
  if (offset >
      static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - bytes)
    fail("read offset overflow");
  while (bytes) {
    if (stop.stop_requested())
      fail("expert load cancelled");
    const auto chunk = std::min<std::size_t>(bytes, 64u << 20);
    const auto n = ::pread(fd, dst, chunk, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      fail(n == 0 ? "short expert payload read"
                  : std::string("pread: ") + std::strerror(errno));
    dst += n;
    offset += n;
    bytes -= n;
  }
}
void check_stat(int fd, std::uint64_t bytes, std::uint64_t mtime) {
  struct stat st{};
  if (::fstat(fd, &st) != 0)
    fail("fstat source shard failed");
  const auto ns =
      static_cast<std::uint64_t>(st.st_mtim.tv_sec) * 1000000000ull +
      st.st_mtim.tv_nsec;
  if (!S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<std::uint64_t>(st.st_size) != bytes || ns != mtime)
    fail("source shard changed since catalog creation");
}
struct Range {
  ExpertPart part;
  std::string shard;
  std::string header_hash;
  std::uint64_t offset{}, shard_bytes{}, mtime{}, data_start{};
};
} // namespace

std::string sha256(const void *data, std::size_t bytes) {
  std::array<unsigned char, EVP_MAX_MD_SIZE> result{};
  unsigned int length = 0;
  if (EVP_Digest(data, bytes, result.data(), &length, EVP_sha256(), nullptr) !=
          1 ||
      length != 32)
    fail("SHA256 failed");
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (unsigned int i = 0; i < length; ++i) {
    out += hex[result[i] >> 4];
    out += hex[result[i] & 15];
  }
  return out;
}

struct ExpertStore::Impl {
  std::unique_ptr<sqlite3, DbClose> db;
  std::filesystem::path root;
  std::string identity;
  mutable std::mutex mutex;
  mutable std::map<std::string, std::shared_ptr<Fd>> files;

  std::vector<Range> ranges(ExpertId id) const {
    if (id.layer < 0 || id.expert < 0)
      fail("negative expert ID");
    const char *family = nullptr;
    switch (id.family) {
    case ExpertFamily::main:
      family = "main";
      break;
    case ExpertFamily::mtp:
      family = "mtp";
      break;
    default:
      fail("invalid expert family");
    }
    auto q = prepare(
        db.get(),
        "SELECT t.name,p.projection,p.kind,t.dtype,t.shape,t.offset,t.bytes,"
        "s.name,s.bytes,s.mtime_ns,s.data_start,s.header_sha256 "
        "FROM expert_parts p JOIN tensors t ON t.name=p.tensor JOIN shards s "
        "ON s.name=t.shard "
        "WHERE p.family=? AND p.layer=? AND p.expert=? ORDER BY "
        "p.projection,p.kind DESC");
    sqlite3_bind_text(q.get(), 1, family, -1, SQLITE_STATIC);
    sqlite3_bind_int(q.get(), 2, id.layer);
    sqlite3_bind_int(q.get(), 3, id.expert);
    std::vector<Range> out;
    int rc;
    while ((rc = sqlite3_step(q.get())) == SQLITE_ROW) {
      Range r;
      r.part.name = text(q.get(), 0);
      r.part.projection = text(q.get(), 1);
      r.part.kind = text(q.get(), 2);
      r.part.dtype = text(q.get(), 3);
      r.part.shape = text(q.get(), 4);
      r.offset = integer(q.get(), 5);
      r.part.bytes = integer(q.get(), 6);
      r.shard = text(q.get(), 7);
      r.shard_bytes = integer(q.get(), 8);
      r.mtime = integer(q.get(), 9);
      r.data_start = integer(q.get(), 10);
      r.header_hash = text(q.get(), 11);
      if (r.offset < r.data_start || r.offset > r.shard_bytes ||
          r.part.bytes > r.shard_bytes - r.offset)
        fail("expert range outside source shard");
      out.push_back(std::move(r));
    }
    if (rc != SQLITE_DONE)
      fail(sqlite3_errmsg(db.get()));
    if (out.size() != 6)
      fail("expert does not have exactly six native weight/scale tensors");
    const std::array<std::string, 3> projections{"w1", "w2", "w3"};
    for (std::size_t p = 0; p < 3; ++p) {
      const auto &w = out[2 * p].part, &s = out[2 * p + 1].part;
      if (w.projection != projections[p] || s.projection != projections[p] ||
          w.kind != "weight" || s.kind != "scale" || w.dtype != "I8" ||
          s.dtype != "F8_E8M0" || w.bytes == 0 || s.bytes != w.bytes / 16 ||
          w.bytes % 16)
        fail("invalid packed FP4 expert catalog layout");
    }
    return out;
  }
  Range tensor(const std::string &name) const {
  auto q = prepare(
      db.get(),
      "SELECT t.dtype,t.shape,t.offset,t.bytes,s.name,s.bytes,s.mtime_ns,"
      "s.data_start,s.header_sha256 FROM tensors t JOIN shards s ON "
      "s.name=t.shard WHERE t.name=?");
  sqlite3_bind_text(q.get(), 1, name.c_str(), -1, SQLITE_TRANSIENT);
  if (sqlite3_step(q.get()) != SQLITE_ROW)
    fail("tensor not found: " + name);
  Range r;
  r.part.name = name;
  r.part.dtype = text(q.get(), 0);
  r.part.shape = text(q.get(), 1);
  r.part.bytes = integer(q.get(), 3);
  r.offset = integer(q.get(), 2);
  r.shard = text(q.get(), 4);
  r.shard_bytes = integer(q.get(), 5);
  r.mtime = integer(q.get(), 6);
  r.data_start = integer(q.get(), 7);
  r.header_hash = text(q.get(), 8);
  if (r.offset < r.data_start || r.offset > r.shard_bytes ||
      r.part.bytes > r.shard_bytes - r.offset)
    fail("tensor range outside shard");
  return r;
  }
  std::shared_ptr<Fd> file(const Range &r) const {
    std::lock_guard<std::mutex> lock(mutex);
    auto found = files.find(r.shard);
    if (found != files.end()) {
      check_stat(found->second->value, r.shard_bytes, r.mtime);
      return found->second;
    }
    const std::filesystem::path rel(r.shard);
    if (rel.is_absolute())
      fail("absolute source shard path");
    for (const auto &piece : rel)
      if (piece == "..")
        fail("source shard path traversal");
    const auto path = std::filesystem::canonical(root / rel);
    const auto within = path.lexically_relative(root);
    if (within.empty() || *within.begin() == "..")
      fail("source shard escapes checkpoint root");
    auto fd = std::make_shared<Fd>(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd->value < 0)
      fail(std::string("open source shard: ") + std::strerror(errno));
    check_stat(fd->value, r.shard_bytes, r.mtime);
    if (r.data_start < 10 || r.data_start > 64ull * 1024 * 1024 + 8)
      fail("invalid source header range");
    std::array<std::byte, 8> prefix{};
    read_exact(fd->value, prefix.data(), 8, 0);
    std::uint64_t length = 0;
    for (int i = 0; i < 8; ++i)
      length |= std::uint64_t(std::to_integer<unsigned char>(prefix[i]))
                << (8 * i);
    if (length != r.data_start - 8)
      fail("source safetensors header length changed");
    std::vector<std::byte> header(length);
    read_exact(fd->value, header.data(), header.size(), 8);
    if (sha256(header.data(), header.size()) != r.header_hash)
      fail("source safetensors header hash changed");
    check_stat(fd->value, r.shard_bytes, r.mtime);
    files.emplace(r.shard, fd);
    return fd;
  }
};

ExpertStore::ExpertStore(const std::filesystem::path &catalog,
                         const std::filesystem::path &override_root)
    : impl_(std::make_unique<Impl>()) {
  sqlite3 *raw = nullptr;
  const int rc =
      sqlite3_open_v2(catalog.c_str(), &raw,
                      SQLITE_OPEN_READONLY | SQLITE_OPEN_FULLMUTEX, nullptr);
  impl_->db.reset(raw);
  if (rc != SQLITE_OK)
    fail("cannot open expert catalog");
  if (metadata(raw, "schema_version") != "1" ||
      metadata(raw, "native_expert_format") != "e2m1_ue8m0_block32")
    fail("unsupported expert catalog schema/format");
  impl_->identity = metadata(raw, "source_identity");
  if (impl_->identity.size() != 64 ||
      impl_->identity.find_first_not_of("0123456789abcdef") !=
          std::string::npos)
    fail("invalid source identity");
  impl_->root = std::filesystem::canonical(
      override_root.empty()
          ? std::filesystem::path(metadata(raw, "source_root"))
          : override_root);
}
TensorSlice ExpertStore::read_tensor(const std::string &name,
                                     std::size_t offset, std::size_t bytes,
                                     std::stop_token stop) const {
  if (stop.stop_requested())
    fail("tensor read cancelled");
  const auto r = impl_->tensor(name);
  TensorSlice out;
  out.name = name;
  out.dtype = r.part.dtype;
  out.shape = r.part.shape;
  out.source_identity = impl_->identity;
  out.tensor_bytes = r.part.bytes;
  if (offset > out.tensor_bytes)
    fail("tensor slice offset out of range");
  if (!bytes)
    bytes = out.tensor_bytes - offset;
  if (bytes > out.tensor_bytes - offset || bytes > 256ull * 1024 * 1024)
    fail("tensor slice outside range or allocation bound");
  out.slice_offset = offset;
  auto fd = impl_->file(r);
  out.data.resize(bytes);
  read_exact(fd->value, out.data.data(), bytes, r.offset + offset, stop);
  check_stat(fd->value, r.shard_bytes, r.mtime);
  out.sha256 = sha256(out.data.data(), out.data.size());
  return out;
}
TensorSlice ExpertStore::read_rows(const std::string &name,
                                   std::size_t row_bytes,
                                   std::span<const std::uint64_t> rows,
                                   std::size_t workers,
                                   std::stop_token stop) const {
  if (stop.stop_requested()) fail("row read cancelled");
  constexpr std::size_t max_bytes = 256ull * 1024 * 1024;
  if (!row_bytes || row_bytes > 1024 * 1024 || rows.empty() ||
      rows.size() > 65536 || !workers || workers > 32 ||
      rows.size() > max_bytes / row_bytes)
    fail("invalid row batch geometry or worker limit");
  const auto r = impl_->tensor(name);
  if (r.part.bytes % row_bytes) fail("row width does not divide tensor");
  for (const auto row : rows)
    if (row >= r.part.bytes / row_bytes) fail("row index outside tensor");
  auto fd = impl_->file(r);
  TensorSlice out;
  out.name = name;
  out.dtype = "U8";
  out.shape = "[" + std::to_string(rows.size()) + "," +
              std::to_string(row_bytes) + "]";
  out.source_identity = impl_->identity;
  out.tensor_bytes = rows.size() * row_bytes;
  out.data.resize(out.tensor_bytes);
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex error_mutex;
  std::exception_ptr error;
  auto read = [&] {
    try {
      while (!failed.load(std::memory_order_relaxed)) {
        const auto index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= rows.size()) break;
        read_exact(fd->value, out.data.data() + index * row_bytes, row_bytes,
                   r.offset + rows[index] * row_bytes, stop);
      }
    } catch (...) {
      std::lock_guard lock(error_mutex);
      if (!error) error = std::current_exception();
      failed.store(true, std::memory_order_relaxed);
    }
  };
  if (workers == 1) read();
  else {
    std::vector<std::jthread> threads;
    for (std::size_t i = 0; i < std::min(workers, rows.size()); ++i)
      threads.emplace_back(read);
  }
  if (error) std::rethrow_exception(error);
  check_stat(fd->value, r.shard_bytes, r.mtime);
  out.sha256 = sha256(out.data.data(), out.data.size());
  return out;
}
ExpertStore::~ExpertStore() = default;
const std::string &ExpertStore::source_identity() const {
  return impl_->identity;
}
std::size_t ExpertStore::expert_bytes(ExpertId id) const {
  const auto ranges = impl_->ranges(id);
  std::size_t total = 0;
  for (const auto &r : ranges) {
    if (r.part.bytes > std::numeric_limits<std::size_t>::max() - total)
      fail("expert size overflow");
    total += r.part.bytes;
  }
  return total;
}
std::shared_ptr<const ExpertBlob>
ExpertStore::load(ExpertId id, std::stop_token stop) const {
  if (stop.stop_requested())
    fail("expert load cancelled");
  const auto ranges = impl_->ranges(id);
  auto out = std::make_shared<ExpertBlob>();
  out->id = id;
  out->source_identity = impl_->identity;
  std::size_t total = 0;
  for (const auto &r : ranges) {
    if (r.part.bytes > std::numeric_limits<std::size_t>::max() - total)
      fail("expert size overflow");
    total += r.part.bytes;
  }
  // Limit corrupt catalogs independently of physical memory; native experts
  // are ~18 MiB. Larger models need an explicit revised bound.
  if (total > 256ull * 1024 * 1024)
    fail("expert exceeds native reader allocation bound");
  out->data.resize(total);
  std::vector<std::shared_ptr<Fd>> opened;
  opened.reserve(ranges.size());
  std::size_t cursor = 0;
  for (const auto &r : ranges) {
    auto fd = impl_->file(r);
    read_exact(fd->value, out->data.data() + cursor, r.part.bytes, r.offset,
               stop);
    auto part = r.part;
    part.offset = cursor;
    out->parts.push_back(std::move(part));
    cursor += r.part.bytes;
    opened.push_back(std::move(fd));
  }
  for (std::size_t i = 0; i < opened.size(); ++i)
    check_stat(opened[i]->value, ranges[i].shard_bytes, ranges[i].mtime);
  out->sha256 = sha256(out->data.data(), out->data.size());
  return out;
}
} // namespace ds41
