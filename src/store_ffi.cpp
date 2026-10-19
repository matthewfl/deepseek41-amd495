#include "ds41/store_ffi.h"
#include "ds41/expert_cache.hpp"
#include <chrono>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>

// Host-only ABI. All returned payloads have opaque owners with explicit
// destruction; views remain valid until that owner is released.
namespace {
thread_local std::string error;
template <class F> auto guard(F call) noexcept -> decltype(call()) {
  try {
    error.clear();
    return call();
  } catch (const std::exception &e) {
    error = e.what();
  } catch (...) {
    error = "unknown native store failure";
  }
  return {};
}
using Store = std::shared_ptr<ds41::ExpertStore>;
struct Cache {
  Store store;
  ds41::ExpertCache core;
  Cache(Store source, std::size_t budget, std::size_t workers)
      : store(std::move(source)),
        core(store->source_identity(), budget, workers,
             [source = store](const ds41::RepresentationKey &key,
                              std::stop_token stop) {
               if (key.format != "e2m1_ue8m0_block32" ||
                   key.quantizer_version != "official")
                 throw std::invalid_argument(
                     "representation codec not implemented");
               return source->load(key.expert, stop);
             }) {}
};
struct Pending {
  std::shared_future<ds41::ExpertLease> future;
};
ds41::ExpertId id(int family, int layer, int expert) {
  if (family != 0 && family != 1)
    throw std::invalid_argument("invalid expert family");
  return {family ? ds41::ExpertFamily::mtp : ds41::ExpertFamily::main, layer,
          expert};
}
ds41::RepresentationKey key(int family, int layer, int expert) {
  return {id(family, layer, expert), "e2m1_ue8m0_block32", "official"};
}
} // namespace
extern "C" {
std::uint32_t ds41_store_abi_version() noexcept { return 1; }
const char *ds41_store_error() noexcept { return error.c_str(); }
void *ds41_store_open(const char *catalog) noexcept {
  return guard([&]() -> void * {
    if (!catalog)
      throw std::invalid_argument("null catalog");
    return new Store(std::make_shared<ds41::ExpertStore>(catalog));
  });
}
void ds41_store_close(void *store) noexcept {
  delete static_cast<Store *>(store);
}
void *ds41_tensor_read(void *store, const char *name, std::size_t offset,
                       std::size_t bytes) noexcept {
  return guard([&]() -> void * {
    if (!store || !name)
      throw std::invalid_argument("null tensor read operand");
    return new ds41::TensorSlice(
        (*static_cast<Store *>(store))->read_tensor(name, offset, bytes));
  });
}
void *ds41_tensor_rows_read(void *store, const char *name, size_t row_bytes,
                            const uint64_t *rows, size_t count,
                            size_t workers) noexcept {
  return guard([&]() -> void * {
    if (!store || !name || !rows || !count || count > 65536)
      throw std::invalid_argument("invalid row batch arguments");
    return new ds41::TensorSlice((*static_cast<Store *>(store))->read_rows(
        name, row_bytes, std::span<const std::uint64_t>(rows, count), workers));
  });
}
void ds41_tensor_release(void *handle) noexcept {
  delete static_cast<ds41::TensorSlice *>(handle);
}
int ds41_tensor_get_view(void *handle, Ds41TensorView *view) noexcept {
  return guard([&] {
    if (!handle || !view)
      throw std::invalid_argument("null tensor view");
    auto &t = *static_cast<ds41::TensorSlice *>(handle);
    *view = {t.data.data(),   t.data.size(),
             t.tensor_bytes,  t.slice_offset,
             t.name.c_str(),  t.dtype.c_str(),
             t.shape.c_str(), t.source_identity.c_str(),
             t.sha256.c_str()};
    return 1;
  });
}
void *ds41_cache_open(void *store, std::size_t budget,
                      std::size_t workers) noexcept {
  return guard([&]() -> void * {
    if (!store)
      throw std::invalid_argument("null store");
    return new Cache(*static_cast<Store *>(store), budget, workers);
  });
}
void ds41_cache_close(void *cache) noexcept {
  delete static_cast<Cache *>(cache);
}
void *ds41_cache_request(void *cache, int family, int layer,
                         int expert) noexcept {
  return guard([&]() -> void * {
    if (!cache)
      throw std::invalid_argument("null cache");
    auto &c = *static_cast<Cache *>(cache);
    auto k = key(family, layer, expert);
    auto bytes = c.store->expert_bytes(k.expert);
    return new Pending{c.core.request(k, bytes)};
  });
}
void ds41_pending_release(void *pending) noexcept {
  delete static_cast<Pending *>(pending);
}
int ds41_pending_ready(void *pending) noexcept {
  return guard([&] {
    if (!pending)
      throw std::invalid_argument("null pending load");
    return static_cast<Pending *>(pending)->future.wait_for(
               std::chrono::seconds(0)) == std::future_status::ready
               ? 2
               : 1;
  });
}
void *ds41_pending_result(void *pending) noexcept {
  return guard([&]() -> void * {
    if (!pending)
      throw std::invalid_argument("null pending load");
    return new ds41::ExpertLease(static_cast<Pending *>(pending)->future.get());
  });
}
void *ds41_expert_retain(void *lease) noexcept {
  return guard([&]() -> void * {
    if (!lease)
      throw std::invalid_argument("null expert");
    return new ds41::ExpertLease(*static_cast<ds41::ExpertLease *>(lease));
  });
}
void ds41_expert_release(void *lease) noexcept {
  delete static_cast<ds41::ExpertLease *>(lease);
}
int ds41_expert_part(void *lease, int projection, int kind,
                     Ds41TensorView *view) noexcept {
  return guard([&] {
    if (!lease || !view || projection < 1 || projection > 3 ||
        (kind != 0 && kind != 1))
      throw std::invalid_argument("invalid expert part request");
    auto &b = (*static_cast<ds41::ExpertLease *>(lease))->blob();
    const std::string name = "w" + std::to_string(projection);
    for (const auto &p : b.parts)
      if (p.projection == name && p.kind == (kind ? "scale" : "weight")) {
        *view = {b.data.data() + p.offset,
                 p.bytes,
                 p.bytes,
                 0,
                 p.name.c_str(),
                 p.dtype.c_str(),
                 p.shape.c_str(),
                 b.source_identity.c_str(),
                 b.sha256.c_str()};
        return 1;
      }
    throw std::runtime_error("missing expert part");
  });
}
int ds41_cache_budget(void *cache, std::size_t bytes) noexcept {
  return guard([&] {
    if (!cache)
      throw std::invalid_argument("null cache");
    static_cast<Cache *>(cache)->core.set_budget(bytes);
    return 1;
  });
}
int ds41_cache_publish(void *cache, const int *triples,
                       std::size_t count) noexcept {
  return guard([&] {
    if (!cache || !triples || !count || count > 4096)
      throw std::invalid_argument("invalid publication");
    std::vector<ds41::RepresentationKey> keys;
    keys.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      keys.push_back(
          key(triples[3 * i], triples[3 * i + 1], triples[3 * i + 2]));
    return static_cast<Cache *>(cache)->core.publish(keys) ? 2 : 1;
  });
}
void *ds41_cache_snapshot(void *cache, const int *triples,
                          std::size_t count) noexcept {
  return guard([&]() -> void * {
    if (!cache || !triples || !count || count > 4096)
      throw std::invalid_argument("invalid snapshot");
    std::vector<ds41::ExpertId> ids;
    ids.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
      ids.push_back(id(triples[3 * i], triples[3 * i + 1], triples[3 * i + 2]));
    return new ds41::ExpertSnapshot(
        static_cast<Cache *>(cache)->core.snapshot(ids));
  });
}
void ds41_snapshot_release(void *snapshot) noexcept {
  delete static_cast<ds41::ExpertSnapshot *>(snapshot);
}
void *ds41_snapshot_expert(void *snapshot, int family, int layer,
                           int expert) noexcept {
  return guard([&]() -> void * {
    if (!snapshot)
      throw std::invalid_argument("null snapshot");
    auto &s = *static_cast<ds41::ExpertSnapshot *>(snapshot);
    return new ds41::ExpertLease(s.experts.at(id(family, layer, expert)));
  });
}
int ds41_cache_cancel(void *cache, int family, int layer, int expert) noexcept {
  return guard([&] {
    if (!cache)
      throw std::invalid_argument("null cache");
    return static_cast<Cache *>(cache)->core.cancel(key(family, layer, expert))
               ? 2
               : 1;
  });
}
int ds41_snapshot_epoch(void *snapshot, std::uint64_t *out) noexcept {
  return guard([&] {
    if (!snapshot || !out)
      throw std::invalid_argument("null snapshot epoch");
    *out = static_cast<ds41::ExpertSnapshot *>(snapshot)->epoch;
    return 1;
  });
}
const char *ds41_cache_stats(void *cache) noexcept {
  return guard([&]() -> const char * {
    if (!cache)
      throw std::invalid_argument("null cache");
    auto s = static_cast<Cache *>(cache)->core.stats();
    thread_local std::string json;
    std::ostringstream out;
    out << "{\"budget_bytes\":" << s.budget_bytes
        << ",\"resident_bytes\":" << s.resident_bytes
        << ",\"reserved_bytes\":" << s.reserved_bytes
        << ",\"over_budget_bytes\":" << s.over_budget_bytes
        << ",\"resident_versions\":" << s.resident_versions
        << ",\"pending_loads\":" << s.pending_loads << ",\"epoch\":" << s.epoch
        << ",\"hits\":" << s.hits << ",\"deduplicated\":" << s.deduplicated
        << ",\"loader_calls\":" << s.loader_calls
        << ",\"cancelled\":" << s.cancelled << ",\"failed\":" << s.failed
        << ",\"evicted\":" << s.evicted << "}";
    json = out.str();
    return json.c_str();
  });
}
}
