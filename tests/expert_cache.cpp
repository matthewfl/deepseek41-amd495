#include "ds41/expert_cache.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      throw std::runtime_error("CHECK failed: " #x);                           \
  } while (0)
using namespace ds41;
const std::string source(64, 'a');
RepresentationKey key(int expert, const std::string &format = "fp2",
                      const std::string &version = "v1") {
  return {{ExpertFamily::main, 0, expert}, format, version};
}
std::shared_ptr<const ExpertBlob> blob(const RepresentationKey &k,
                                       std::size_t bytes) {
  auto b = std::make_shared<ExpertBlob>();
  b->id = k.expert;
  b->source_identity = source;
  b->format = k.format;
  b->data.resize(bytes, std::byte(k.expert.expert));
  b->sha256 = sha256(b->data.data(), b->data.size());
  return b;
}
template <class F> void throws(F &&f) {
  bool threw = false;
  try {
    f();
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw);
}
void promotion_and_pinned_epochs() {
  std::promise<void> began, release;
  auto released = release.get_future().share();
  std::atomic<int> high_loads{};
  ExpertCache cache(source, 24, 2,
                    [&](const RepresentationKey &k, std::stop_token) {
                      if (k.format == "fp4") {
                        ++high_loads;
                        began.set_value();
                        released.wait();
                        return blob(k, 16);
                      }
                      return blob(k, 8);
                    });
  const auto low = key(0), high = key(0, "fp4");
  const std::array id{low.expert};
  auto low_ticket = cache.request(low, 8);
  CHECK(low_ticket.get()->key() == low);
  CHECK(cache.publish(std::array{low}));
  auto before = cache.snapshot(id);
  CHECK(before.epoch == 1);
  auto high_ticket = cache.request(high, 16);
  began.get_future().wait();
  auto duplicate = cache.request(high, 16);
  CHECK(high_loads == 1);
  CHECK(cache.stats().reserved_bytes == 16);
  CHECK(cache.stats().resident_bytes == 8);
  CHECK(cache.snapshot(id).experts.at(low.expert)->key() == low);
  CHECK(!cache.publish(std::array{high}));
  release.set_value();
  CHECK(high_ticket.get()->key() == high);
  CHECK(duplicate.get()->key() == high);
  CHECK(cache.snapshot(id).experts.at(low.expert)->key() ==
        low); // Ready alone does not publish.
  CHECK(cache.publish(std::array{high}));
  auto after = cache.snapshot(id);
  CHECK(after.epoch == 2);
  CHECK(after.experts.at(low.expert)->key() == high);
  CHECK(before.experts.at(low.expert)->key() == low);
  cache.set_budget(16);
  CHECK(cache.stats().over_budget_bytes == 8); // Low is still leased.
  before = {};
  low_ticket = {};
  cache.trim();
  CHECK(cache.stats().resident_bytes == 16);
  after = {};
  high_ticket = {};
  duplicate = {};
  cache.set_budget(0);
  CHECK(cache.stats().resident_bytes == 0);
  CHECK(cache.stats().deduplicated == 1);
  throws([&] { cache.snapshot(id); });
}
void atomic_batch_publication() {
  ExpertCache cache(
      source, 32, 2,
      [](const RepresentationKey &k, std::stop_token) { return blob(k, 8); });
  auto first = key(0), second = key(1);
  cache.request(first, 8).get();
  CHECK(cache.publish(std::array{first}));
  CHECK(!cache.publish(std::array{first, second}));
  CHECK(cache.stats().epoch == 1);
  cache.request(second, 8).get();
  CHECK(cache.publish(std::array{first, second}));
  CHECK(cache.stats().epoch == 2);
  CHECK(!cache.publish(std::array{first, first}));
  CHECK(cache.stats().epoch == 2);
}
void cancellation_and_reservations() {
  std::promise<void> began;
  std::mutex mutex;
  std::condition_variable_any wake;
  ExpertCache cache(source, 16, 1,
                    [&](const RepresentationKey &k, std::stop_token stop) {
                      if (k.expert.expert == 0) {
                        began.set_value();
                        std::unique_lock lock(mutex);
                        wake.wait(lock, stop, [] { return false; });
                        throw std::runtime_error("cancelled fixture read");
                      }
                      return blob(k, 8);
                    });
  auto active = cache.request(key(0), 8);
  began.get_future().wait();
  auto queued = cache.request(key(1), 8);
  CHECK(cache.stats().reserved_bytes == 16);
  CHECK(cache.cancel(key(1)));
  throws([&] { queued.get(); });
  CHECK(cache.stats().reserved_bytes == 8);
  CHECK(cache.cancel(key(0)));
  throws([&] { active.get(); });
  CHECK(cache.stats().reserved_bytes == 0);
  CHECK(cache.stats().pending_loads == 0);
  CHECK(!cache.cancel(key(0)));
  CHECK(cache.request(key(2), 8).get()->key() == key(2));
}
void shrink_stops_loading() {
  std::promise<void> began;
  std::mutex mutex;
  std::condition_variable_any wake;
  ExpertCache cache(source, 16, 1,
                    [&](const RepresentationKey &, std::stop_token stop)
                        -> std::shared_ptr<const ExpertBlob> {
                      began.set_value();
                      std::unique_lock lock(mutex);
                      wake.wait(lock, stop, [] { return false; });
                      throw std::runtime_error("stopped");
                    });
  auto ticket = cache.request(key(0), 16);
  began.get_future().wait();
  cache.set_budget(0);
  throws([&] { ticket.get(); });
  CHECK(cache.stats().resident_bytes == 0);
  CHECK(cache.stats().reserved_bytes == 0);
}
void errors_and_lru() {
  ExpertCache cache(source, 16, 1,
                    [](const RepresentationKey &k, std::stop_token) {
                      if (k.expert.expert == 2)
                        throw std::runtime_error("synthetic IO error");
                      return blob(k, k.expert.expert == 3 ? 32 : 8);
                    });
  cache.request(key(0), 8).get();
  cache.request(key(1), 8).get();
  CHECK(cache.find(key(0)));
  throws([&] { cache.request(key(2), 8).get(); });
  CHECK(cache.find(key(0)));
  CHECK(!cache.find(key(1)));
  CHECK(cache.stats().reserved_bytes == 0);
  throws([&] { cache.request(key(3), 8).get(); });
  CHECK(cache.stats().reserved_bytes == 0);
  CHECK(!cache.find(key(3)));
  throws([&] { cache.request(key(4), 17); });
  CHECK(cache.stats().pending_loads == 0);
  auto held = cache.request(key(0), 8);
  CHECK(held.get());
  cache.set_budget(0);
  CHECK(cache.stats().resident_bytes == 8);
  held = {};
  cache.trim();
  CHECK(cache.stats().resident_bytes == 0);
}
void conflicting_reservation() {
  std::promise<void> began, release;
  auto gate = release.get_future().share();
  ExpertCache cache(source, 16, 1,
                    [&](const RepresentationKey &k, std::stop_token) {
                      began.set_value();
                      gate.wait();
                      return blob(k, 8);
                    });
  auto ticket = cache.request(key(0), 8);
  began.get_future().wait();
  throws([&] { cache.request(key(0), 9); });
  release.set_value();
  ticket.get();
}
void invalid_identity() {
  ExpertCache cache(source, 16, 1,
                    [](const RepresentationKey &k, std::stop_token) {
                      auto p = std::make_shared<ExpertBlob>();
                      p->id = k.expert;
                      p->format = k.format;
                      p->source_identity = "wrong";
                      p->data.resize(8);
                      p->sha256 = std::string(64, 'b');
                      return p;
                    });
  throws([&] { cache.request(key(0), 8).get(); });
  CHECK(cache.stats().resident_bytes == 0);
}
void destructor_drains_cancelled_load() {
  std::promise<void> began;
  std::mutex mutex;
  std::condition_variable_any wake;
  std::shared_future<ExpertLease> future;
  {
    ExpertCache cache(source, 16, 1,
                      [&](const RepresentationKey &, std::stop_token stop)
                          -> std::shared_ptr<const ExpertBlob> {
                        began.set_value();
                        std::unique_lock lock(mutex);
                        wake.wait(lock, stop, [] { return false; });
                        throw std::runtime_error("stopped");
                      });
    future = cache.request(key(0), 8);
    began.get_future().wait();
  }
  throws([&] { future.get(); });
}
int main() {
  try {
    promotion_and_pinned_epochs();
    atomic_batch_publication();
    cancellation_and_reservations();
    shrink_stops_loading();
    errors_and_lru();
    conflicting_reservation();
    invalid_identity();
    destructor_drains_cancelled_load();
    std::cout << "PASS: asynchronous promotion, fallback snapshots, epoch "
                 "lifetime, atomic publication, deduplication, cancellation, "
                 "shrink, LRU, IO/identity/budget failures and shutdown\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
