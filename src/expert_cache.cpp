#include "ds41/expert_cache.hpp"
#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

namespace ds41 {
namespace {
std::exception_ptr error(const char *message) {
  return std::make_exception_ptr(std::runtime_error(message));
}
} // namespace
struct ExpertCache::Impl {
  struct Ready {
    ExpertLease version;
    std::size_t bytes;
    std::uint64_t touched;
  };
  struct Pending {
    RepresentationKey key;
    std::size_t bytes{};
    bool started{};
    std::promise<ExpertLease> promise;
    std::shared_future<ExpertLease> future{promise.get_future().share()};
    std::stop_source stop;
  };
  std::string source;
  Loader loader;
  mutable std::mutex mutex;
  std::condition_variable wake;
  bool stopping{};
  const std::exception_ptr cancelled_error = error("expert load cancelled");
  std::map<RepresentationKey, Ready> ready;
  std::map<RepresentationKey, std::shared_ptr<Pending>> pending;
  std::map<ExpertId, RepresentationKey> active;
  std::deque<std::shared_ptr<Pending>> queue;
  std::vector<std::thread> workers;
  ExpertCacheStats counts;
  std::uint64_t clock{};

  bool room(std::size_t needed) const {
    if (counts.resident_bytes > counts.budget_bytes)
      return false;
    const auto free = counts.budget_bytes - counts.resident_bytes;
    return counts.reserved_bytes <= free &&
           needed <= free - counts.reserved_bytes;
  }
  void evict_until(std::size_t needed) {
    while (!room(needed)) {
      auto victim = ready.end();
      for (auto it = ready.begin(); it != ready.end(); ++it)
        if (it->second.version.use_count() == 1 &&
            (victim == ready.end() ||
             it->second.touched < victim->second.touched))
          victim = it;
      if (victim == ready.end())
        return;
      counts.resident_bytes -= victim->second.bytes;
      ready.erase(victim);
      ++counts.evicted;
    }
  }
  void work() {
    for (;;) {
      std::shared_ptr<Pending> job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [&] { return stopping || !queue.empty(); });
        if (queue.empty() && stopping)
          return;
        job = queue.front();
        queue.pop_front();
        job->started = true;
        ++counts.loader_calls;
      }
      ExpertLease version;
      std::exception_ptr failure;
      try {
        if (job->stop.stop_requested())
          throw std::runtime_error("expert load cancelled");
        auto blob = loader(job->key, job->stop.get_token());
        if (!blob || blob.use_count() != 1 || blob->id != job->key.expert ||
            blob->source_identity != source ||
            blob->format != job->key.format || blob->data.empty() ||
            blob->data.capacity() > job->bytes || blob->sha256.size() != 64)
          throw std::runtime_error("loader violated representation "
                                   "identity/ownership/reservation contract");
        version = std::make_shared<ExpertVersion>(job->key, std::move(blob));
      } catch (...) {
        failure = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        // Retain the allocation reservation until any unsuccessful or
        // cancelled payload is destroyed, then wake its future waiter.
        if (job->stop.stop_requested() || stopping) {
          failure = cancelled_error;
          ++counts.cancelled;
        }
        if (!failure) {
          try {
            const auto bytes = version->blob().data.capacity();
            if (!ready.emplace(job->key, Ready{version, bytes, clock + 1})
                     .second)
              throw std::runtime_error("duplicate ready expert version");
            ++clock;
          } catch (...) {
            failure = std::current_exception();
          }
        }
        if (failure) {
          version.reset();
          counts.reserved_bytes -= job->bytes;
          pending.erase(job->key);
          ++counts.failed;
          job->promise.set_exception(failure);
        } else {
          counts.reserved_bytes -= job->bytes;
          counts.resident_bytes += version->blob().data.capacity();
          pending.erase(job->key);
          job->promise.set_value(std::move(version));
        }
        evict_until(0);
      }
    }
  }
};

ExpertCache::ExpertCache(std::string source, std::size_t budget,
                         std::size_t workers, Loader loader)
    : impl_(std::make_unique<Impl>()) {
  if (source.empty() || workers < 1 || workers > 32 || !loader)
    throw std::invalid_argument("invalid cache configuration");
  impl_->source = std::move(source);
  impl_->loader = std::move(loader);
  impl_->counts.budget_bytes = budget;
  try {
    for (std::size_t i = 0; i < workers; ++i)
      impl_->workers.emplace_back([this] { impl_->work(); });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(impl_->mutex);
      impl_->stopping = true;
    }
    impl_->wake.notify_all();
    for (auto &worker : impl_->workers)
      worker.join();
    throw;
  }
}
ExpertCache::~ExpertCache() {
  std::array<std::optional<std::stop_source>, 64> stops;
  std::size_t stop_count = 0;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stopping = true;
    for (auto &[key, pending] : impl_->pending) {
      (void)key;
      stops[stop_count++] = pending->stop;
    }
  }
  for (std::size_t i = 0; i < stop_count; ++i)
    stops[i]->request_stop();
  impl_->wake.notify_all();
  for (auto &worker : impl_->workers)
    worker.join();
}
std::shared_future<ExpertLease> ExpertCache::request(RepresentationKey key,
                                                     std::size_t bytes) {
  if (bytes == 0 || key.expert.layer < 0 || key.expert.expert < 0 ||
      key.format.empty() || key.quantizer_version.empty())
    throw std::invalid_argument("invalid expert load request");
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->stopping)
    throw std::runtime_error("cache is stopping");
  if (auto it = impl_->ready.find(key); it != impl_->ready.end()) {
    if (it->second.bytes > bytes)
      throw std::runtime_error("conflicting ready reservation");
    ++impl_->counts.hits;
    it->second.touched = ++impl_->clock;
    std::promise<ExpertLease> result;
    auto future = result.get_future().share();
    result.set_value(it->second.version);
    return future;
  }
  if (auto it = impl_->pending.find(key); it != impl_->pending.end()) {
    if (it->second->bytes != bytes)
      throw std::runtime_error("conflicting pending reservation");
    ++impl_->counts.deduplicated;
    return it->second->future;
  }
  if (bytes > impl_->counts.budget_bytes || impl_->pending.size() >= 64)
    throw std::runtime_error("expert load exceeds budget or queue limit");
  impl_->evict_until(bytes);
  if (!impl_->room(bytes))
    throw std::runtime_error("expert cache budget is pinned or reserved");
  auto job = std::make_shared<Impl::Pending>();
  job->key = std::move(key);
  job->bytes = bytes;
  impl_->pending.emplace(job->key, job);
  try {
    impl_->queue.push_back(job);
  } catch (...) {
    impl_->pending.erase(job->key);
    throw;
  }
  impl_->counts.reserved_bytes += bytes;
  impl_->wake.notify_one();
  return job->future;
}
ExpertLease ExpertCache::find(const RepresentationKey &key) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto it = impl_->ready.find(key);
  if (it == impl_->ready.end())
    return {};
  it->second.touched = ++impl_->clock;
  return it->second.version;
}
bool ExpertCache::publish(std::span<const RepresentationKey> keys) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  std::map<ExpertId, RepresentationKey> updates;
  for (const auto &key : keys) {
    if (!impl_->ready.contains(key) || updates.contains(key.expert))
      return false;
    updates.emplace(key.expert, key);
  }
  if (keys.empty())
    return true;
  // Copy first so allocation failure cannot partially publish an epoch.
  auto next = impl_->active;
  for (const auto &[id, key] : updates)
    next.insert_or_assign(id, key);
  impl_->active.swap(next);
  ++impl_->counts.epoch;
  return true;
}
ExpertSnapshot ExpertCache::snapshot(std::span<const ExpertId> ids) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  ExpertSnapshot result;
  result.epoch = impl_->counts.epoch;
  for (const auto &id : ids) {
    auto assigned = impl_->active.find(id);
    if (assigned == impl_->active.end())
      throw std::runtime_error("expert has no published representation");
    auto resident = impl_->ready.find(assigned->second);
    if (resident == impl_->ready.end())
      throw std::runtime_error(
          "assigned expert must be reloaded before execution");
    resident->second.touched = ++impl_->clock;
    result.experts.emplace(id, resident->second.version);
  }
  return result;
}
bool ExpertCache::cancel(const RepresentationKey &key) {
  std::shared_ptr<Impl::Pending> job;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->pending.find(key);
    if (it == impl_->pending.end())
      return false;
    job = it->second;
    if (!job->started) {
      std::erase(impl_->queue, job);
      impl_->pending.erase(it);
      impl_->counts.reserved_bytes -= job->bytes;
      ++impl_->counts.cancelled;
      job->promise.set_exception(impl_->cancelled_error);
    }
  }
  job->stop.request_stop();
  return true;
}
void ExpertCache::set_budget(std::size_t bytes) {
  std::array<std::shared_ptr<Impl::Pending>, 64> cancelled;
  std::size_t count = 0;
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->counts.budget_bytes = bytes;
    impl_->evict_until(0);
    if (!impl_->room(0))
      for (const auto &[key, job] : impl_->pending) {
        (void)key;
        cancelled[count++] = job;
      }
  }
  for (std::size_t i = 0; i < count; ++i)
    cancel(cancelled[i]->key);
}
void ExpertCache::trim() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->evict_until(0);
}
ExpertCacheStats ExpertCache::stats() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto out = impl_->counts;
  out.resident_versions = impl_->ready.size();
  out.pending_loads = impl_->pending.size();
  const auto total = out.resident_bytes + out.reserved_bytes;
  out.over_budget_bytes =
      total > out.budget_bytes ? total - out.budget_bytes : 0;
  return out;
}
} // namespace ds41
