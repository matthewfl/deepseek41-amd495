#include "deepseek4/expert_candidate_eval.h"
#include "deepseek4/expert_sample_worker.h"
#include "deepseek4/expert_candidate_store.h"
#include "deepseek4/expert_sample_candidate.h"
#include "ggml.h"
#include "common/official_fp4_index.h"
#include <map>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sys/wait.h>
#include <unistd.h>
using namespace luce::deepseek4::quantization;
// Exercise the production worker scheduling with a real bounded filesystem cursor.
static void check_idle_discovery(const std::filesystem::path &root,
                                 const Provenance &expected, const std::string &id,
                                 bool interrupt, bool stop_pending = false) {
  using namespace luce::deepseek4::maintenance;
  using namespace std::chrono;
  auto state = std::make_shared<IdleState>();
  state->foreground = 1;
  SampleWorker worker(state);
  CandidateDiscoveryCursor cursor;
  std::atomic<int> slices{0}, unrelated{0};
  std::atomic<bool> found{false};
  worker.set_evaluator([&](const SampleBatch &batch, const IdleLease &lease) {
    if (batch.expert != expected.expert) { ++unrelated; return false; }
    auto part = discover_candidate_slice(cursor, root, expected,
                                         [&] { return !lease.cancelled(); });
    assert(part.error.empty());
    for (const auto &candidate : part.candidates) {
      assert(candidate.id == id);
      auto value = load_candidate(root, candidate.id, expected,
                                  [&] { return !lease.cancelled(); });
      assert(!value.accepted);
      found = true;
    }
    ++slices;
    if (!found && !part.scan_complete) throw IdleContinuation();
    return false;
  });
  ds41_sample_record record{};
  record.sequence = record.request_hash = record.position = 1;
  std::fill(std::begin(record.ids), std::end(record.ids), -1);
  record.ids[0] = expected.expert;
  record.ids[1] = (expected.expert + 1) % 384;
  record.routing[0] = record.routing[1] = .1f;
  record.values[0] = .25f;
  assert(worker.offer(expected.layer, 1, record));
  auto wait = [&](auto predicate) {
    const auto deadline = steady_clock::now() + seconds(8);
    while (!predicate() && steady_clock::now() < deadline)
      std::this_thread::sleep_for(milliseconds(10));
    assert(predicate());
  };
  state->foreground = 0;
  ++state->generation;
  worker.wake();
  wait([&] { return slices.load() == 1; });
  if (stop_pending) {
    const auto before = steady_clock::now();
    worker.shutdown();
    assert(steady_clock::now() - before < milliseconds(500));
    assert(slices == 1 && !found);
    return;
  }
  if (interrupt) {
    state->foreground = 1;
    ++state->generation;
    worker.wake();
    std::this_thread::sleep_for(milliseconds(2200));
    assert(slices == 1 && !found);
    state->foreground = 0;
    ++state->generation;
    worker.wake();
  }
  wait([&] { return found.load(); });
  assert(slices == 2);
  // Missing cohorts are revisited only after real foreground, never by the
  // other expert's discovery continuation.
  assert(unrelated == (interrupt ? 2 : 1));
  std::this_thread::sleep_for(milliseconds(2200));
  assert(slices == 2);
  const auto before = steady_clock::now();
  worker.shutdown();
  assert(steady_clock::now() - before < milliseconds(500));
}
static void check_resumable_discovery(const std::filesystem::path &original,
                                     const std::string &original_id,
                                     const Provenance &source) {
  const auto root = std::filesystem::path(original.string() + "-wide");
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  nlohmann::json manifest;
  std::ifstream(original / original_id / "manifest.json") >> manifest;
  std::map<std::string, Provenance> bindings;
  for (int i = 0; i < 1025; ++i) {
    auto binding = source;
    binding.layer = i / 384;
    binding.expert = i % 384;
    manifest["provenance"]["layer"] = binding.layer;
    manifest["provenance"]["expert"] = binding.expert;
    const std::string text = manifest.dump();
    const auto id = ds41_official::detail::sha256(text.data(), text.size());
    std::filesystem::create_directory(root / id);
    std::ofstream(root / id / "manifest.json") << text;
    bindings.emplace(id, std::move(binding));
  }
  std::filesystem::create_directory(root / ".pending-incomplete");
  std::ofstream(root / "unrelated-file") << "ignored";
  // Select an actual filesystem-order entry beyond the first slice. This
  // proves progress without assuming insertion order or a particular FS.
  size_t ordinal = 0;
  std::string selected;
  for (const auto &entry : std::filesystem::directory_iterator(root)) {
    const auto id = entry.path().filename().string();
    if (ordinal >= 1024 && bindings.count(id)) selected = id;
    ++ordinal;
  }
  assert(!selected.empty());
  const auto expected = bindings.at(selected);
  for (int p = 0; p < 3; ++p)
    std::filesystem::create_hard_link(original / original_id / (std::to_string(p) + ".bin"),
                                     root / selected / (std::to_string(p) + ".bin"));
  CandidateDiscoveryCursor cursor;
  auto slice = discover_candidate_slice(cursor, root, expected, [] { return true; });
  assert(slice.entries_scanned == 1024 && !slice.scan_complete && slice.candidates.empty());
  bool cancelled = false;
  try { (void)discover_candidate_slice(cursor, root, expected, [] { return false; }); }
  catch (const Cancelled &) { cancelled = true; }
  assert(cancelled);
  auto fresh_cohort = expected;
  ++fresh_cohort.generation;
  fresh_cohort.calibration_hash = std::string(64, 'b');
  slice = discover_candidate_slice(cursor, root, fresh_cohort, [] { return true; });
  assert(slice.scan_complete && slice.entries_scanned < 1024 && slice.error.empty());
  assert(slice.candidates.size() == 1 && slice.candidates[0].id == selected);
  auto loaded = load_candidate(root, selected, expected, [] { return true; });
  assert(!loaded.accepted); // Discovery/authentication never restores approval.
  check_idle_discovery(root, expected, selected, false);
  check_idle_discovery(root, expected, selected, true);
  check_idle_discovery(root, expected, selected, false, true);
  auto scan = [&](const Provenance &binding) {
    std::vector<StoredCandidate> found;
    bool complete = false;
    for (int i = 0; i < 3 && !complete; ++i) {
      auto part = discover_candidate_slice(cursor, root, binding, [] { return true; });
      assert(part.error.empty() && part.entries_scanned <= 1024);
      found.insert(found.end(), part.candidates.begin(), part.candidates.end());
      complete = part.scan_complete;
    }
    assert(complete);
    return found;
  };
  auto wrong = expected;
  wrong.source_identity = std::string(64, 'c');
  assert(scan(wrong).empty());
  assert(scan(expected).size() == 1); // Source change restarts the cursor.
  write_rollback_selection(root, expected.layer, expected.expert, 1, expected.source_identity,
                           selected, "", true, [] { return true; });
  assert(scan(expected).empty());
  write_rollback_selection(root, expected.layer, expected.expert, 1, expected.source_identity,
                           selected, "", false, [] { return true; }, true);
  assert(scan(expected).size() == 1);
  std::ofstream(root / selected / "manifest.json", std::ios::app) << " ";
  assert(scan(expected).empty()); // Same ID with altered manifest is not authenticated.
  const auto bad_root = root / "unrelated-file";
  auto error = discover_candidate_slice(cursor, bad_root, expected, [] { return true; });
  assert(!error.error.empty() && !error.scan_complete);
  std::filesystem::remove(bad_root);
  std::filesystem::create_directory(bad_root);
  auto recovered = discover_candidate_slice(cursor, bad_root, expected, [] { return true; });
  assert(recovered.error.empty() && recovered.scan_complete && recovered.candidates.empty());
  std::filesystem::remove_all(root);
  std::fprintf(stderr, "PASS resumable discovery beyond1024: cancellation/cohort progress, authenticated same-ID, source/quarantine/corruption/error recovery\n");
}
int main() {
  constexpr size_t dim = 256;
  std::array<std::vector<uint8_t>, 3> w, s;
  NativeExpert native;
  CompactExpert zero;
  std::mt19937 rng(495);
  for (int p = 0; p < 3; ++p) {
    w[p].resize(dim * dim / 2);
    s[p].resize(dim * dim / 32, 121);
    for (size_t k = 0; k < w[p].size(); ++k)
      w[p][k] = uint8_t(rng());
    native[p] = {dim, dim, w[p], s[p]};
    zero[p] = CompactProjection(p == 2 ? 10 : 16, dim, dim);
    zero[p].payload.resize(dim * zero[p].row_bytes());
  }
  auto make = [](int seed) {
    WeightedSample sample;
    sample.request_hash = "independent-" + std::to_string(seed);
    sample.routing = .2f;
    sample.input.resize(dim);
    for (size_t k = 0; k < dim; ++k)
      sample.input[k] = std::sin(float(k * 13 + seed)) * .5f;
    return sample;
  };
  std::array<WeightedSample, 2> train{make(1), make(2)},
      current{make(3), make(4)}, older{make(5), make(6)};
  auto result = build_candidate(native, zero, train, current, older, 10,
                                [] { return true; });
  std::printf("candidate=%g incumbent=%g older=%g\n",
              result.current.candidate.nmse(), result.current.incumbent.nmse(),
              result.older.candidate.nmse());
  assert(result.accepted);
  assert(result.current.requests.size() == 2 &&
         result.current_prefill.requests.size() == 2);
  assert(std::isfinite(result.current_prefill.candidate.nmse()));
  assert(result.current.candidate.nmse() < result.current.incumbent.nmse());
  auto regression = result.current;
  regression.candidate.squared_error *= 100000;
  assert(!improves(regression, result.older));
  auto leaking = current;
  leaking[0].request_hash = train[0].request_hash;
  bool reject = false;
  try {
    build_candidate(native, zero, train, leaking, older, 10,
                    [] { return true; });
  } catch (...) {
    reject = true;
  }
  assert(reject);
  auto duplicate = current;
  duplicate[0].input = train[0].input;
  reject = false;
  try {
    build_candidate(native, zero, train, duplicate, older, 10,
                    [] { return true; });
  } catch (...) {
    reject = true;
  }
  assert(reject);
  const auto dir = std::filesystem::temp_directory_path() /
                   ("ds41-candidate-test-" + std::to_string(getpid()));
  std::filesystem::remove_all(dir);
  Provenance provenance;
  provenance.layer = 0;
  provenance.expert = 76;
  provenance.generation = 3;
  provenance.source_identity = std::string(64, 'a');
  provenance.calibration_hash = result.calibration_hash;
  provenance.current_hash = result.current_hash;
  provenance.older_hash = result.older_hash;
  provenance.official_component_hashes.fill(std::string(64, 'e'));
  provenance.incumbent_component_hashes.fill(std::string(64, 'f'));
  const auto id = save_candidate(dir, result, provenance, [] { return true; });
  // Rollback history restores original evidence, never fresh acceptance.
  auto changed_incumbent = provenance;
  changed_incumbent.incumbent_component_hashes.fill(std::string(64, 'c'));
  const auto historical =
      load_historical_candidate(dir, id, changed_incumbent, [] { return true; });
  assert(!historical.accepted);
  auto wrong_source = provenance;
  wrong_source.source_identity = std::string(64, 'b');
  bool historical_rejected = false;
  try {
      (void)load_historical_candidate(dir, id, wrong_source, [] { return true; });
  } catch (...) {
      historical_rejected = true;
  }
  assert(historical_rejected);
  auto wrong_hash = provenance;
  wrong_hash.official_component_hashes[0] = std::string(64, 'b');
  historical_rejected = false;
  try {
      (void)load_historical_candidate(dir, id, wrong_hash, [] { return true; });
  } catch (...) {
      historical_rejected = true;
  }
  assert(historical_rejected);
  // Interrupted intent remains durable and conservatively excludes B while
  // retaining A as a restart proposal; selected bytes still need revalidation.
  const std::string bad(64, 'b');
  write_rollback_selection(dir, 0, 76, 7, provenance.source_identity, bad, id, false,
                           [] { return true; });
  assert(rollback_selected_candidate(dir, 0, 76, provenance.source_identity, [] { return true; }) ==
         id);
  assert(candidate_quarantined(dir, bad, 0, 76, provenance.source_identity, [] { return true; }));
  write_rollback_selection(dir, 0, 76, 7, provenance.source_identity, bad, id, true,
                           [] { return true; });
  assert(rollback_selected_candidate(dir, 0, 76, provenance.source_identity, [] { return true; }) ==
         id);
  write_rollback_selection(dir, 0, 76, 7, provenance.source_identity, id, "", false,
                           [] { return true; });
  assert(discover_candidates(dir, provenance, [] { return true; }).empty());
  assert(rollback_selected_candidate(dir, 0, 76, provenance.source_identity, [] { return true; }) ==
         "");
  std::vector<luce::deepseek4::RollbackRecoveryInfo> recovered;
  const RollbackRecoveryObserver observe = [&](int layer, int expert, const auto &evidence) {
      assert(layer == 0 && expert == 76);
      recovered.push_back(evidence);
  };
  // An intent is observed honestly but cannot count as committed recovery.
  assert(discover_candidates(dir, provenance, [] { return true; }, 8, observe).empty());
  assert(recovered.size() == 1 && !recovered.back().committed);
  write_rollback_selection(dir, 0, 76, 7, provenance.source_identity, id, "", true,
                           [] { return true; });
  assert(rollback_selected_candidate(dir, 0, 76, provenance.source_identity,
                                     [] { return true; }) == "");
  assert(recovered.size() == 1); // Merely reading the journal emits no discovery evidence.
  assert(discover_candidates(dir, provenance, [] { return true; }, 8, observe).empty());
  assert(recovered.size() == 2 && recovered.back().committed);
  assert(recovered.back().source_identity == provenance.source_identity);
  assert(recovered.back().selected_id.empty() && recovered.back().quarantined_id == id);
  auto wrong_recovery_source = provenance;
  wrong_recovery_source.source_identity = std::string(64, 'c');
  (void)discover_candidates(dir, wrong_recovery_source, [] { return true; }, 8, observe);
  assert(recovered.size() == 2); // No source-bound evidence from a mismatched journal.
  // A stale owner CAS durably aborts the selection and quarantine intent.
  write_rollback_selection(
      dir, 0, 76, 7, provenance.source_identity, id, "", false, [] { return true; }, true);
  assert(!rollback_selected_candidate(dir, 0, 76, provenance.source_identity, [] { return true; }));
  assert(!candidate_quarantined(dir, id, 0, 76, provenance.source_identity, [] { return true; }));
  const auto discovered = discover_candidates(dir, provenance, [] { return true; }, 8, observe);
  assert(recovered.size() == 2); // Aborted journal never becomes recovery evidence.
  assert(discovered.size() == 1 && discovered[0].id == id);
  auto stale = provenance;
  stale.incumbent_component_hashes[0] = std::string(64, 'b');
  assert(discover_candidates(dir, stale, [] { return true; }).empty());
  std::filesystem::create_directory(dir / ".pending-incomplete");
  assert(discover_candidates(dir, provenance, [] { return true; }).size() == 1);
  std::array<std::byte, 1 << 20> pinned_test_buffer{};
  std::pmr::monotonic_buffer_resource bounded(pinned_test_buffer.data(), pinned_test_buffer.size(),
                                              std::pmr::null_memory_resource());
  const auto loaded = load_candidate(dir, id, provenance, [] { return true; }, &bounded);
  assert(loaded.weights[0].payload.get_allocator().resource() == &bounded);
  for (int p = 0; p < 3; ++p)
      assert(loaded.weights[p].payload == result.weights[p].payload);
  assert(id == save_candidate(dir, result, provenance, [] { return true; }));
  check_resumable_discovery(dir, id, provenance);
  // A fresh process owns no candidate payload: restart discovery and reload
  // must reconstruct bytes from disk, then pass independent new cohorts.
  const pid_t restarted = ::fork();
  assert(restarted >= 0);
  if (restarted == 0) {
    try {
      const auto options =
          discover_candidates(dir, provenance, [] { return true; });
      assert(options.size() == 1);
      auto restored = load_candidate(dir, options[0].id, options[0].provenance,
                                     [] { return true; });
      std::array<WeightedSample, 2> fresh{make(17), make(18)},
          frozen{make(19), make(20)};
      restored.current = evaluate(native, zero, restored.weights, fresh, 10,
                                  [] { return true; });
      restored.older = evaluate(native, zero, restored.weights, frozen, 10,
                                [] { return true; });
      assert(improves(restored.current, restored.older));
      assert(restored.calibration_hash == provenance.calibration_hash);
      ::_exit(0);
    } catch (...) {
      ::_exit(1);
    }
  }
  int restarted_status = 0;
  assert(::waitpid(restarted, &restarted_status, 0) == restarted);
  assert(WIFEXITED(restarted_status) && WEXITSTATUS(restarted_status) == 0);

  provenance.generation++;
  reject = false;
  try {
    load_candidate(dir, id, provenance, [] { return true; });
  } catch (...) {
    reject = true;
  }
  assert(reject);
  provenance.generation--;
  const auto cancel_dir = std::filesystem::path(dir.string() + "-cancel");
  std::filesystem::remove_all(cancel_dir);
  int checkpoints = 0;
  reject = false;
  try {
    save_candidate(cancel_dir, result, provenance,
                   [&] { return ++checkpoints < 4; });
  } catch (const Cancelled &) {
    reject = true;
  }
  assert(reject);
  assert(std::filesystem::is_empty(cancel_dir));
  reject = false;
  try {
    save_candidate(cancel_dir, result, provenance, [] { return true; }, 1);
  } catch (...) {
    reject = true;
  }
  assert(reject && std::filesystem::is_empty(cancel_dir));
  std::filesystem::remove_all(cancel_dir);
  {
    std::fstream file(dir / id / "0.bin",
                      std::ios::in | std::ios::out | std::ios::binary);
    char c;
    file.get(c);
    file.seekp(0);
    file.put(c ^ 1);
  }
  reject = false;
  try {
    load_candidate(dir, id, provenance, [] { return true; });
  } catch (...) {
    reject = true;
  }
  assert(reject);
  std::filesystem::remove_all(dir);
  std::printf("PASS synthetic fullweightedFFN officialreference; "
              "currentNMSE=%g oldNMSE=%g; leakage/regression rejected; atomic "
              "sidecar+provenance+corruption\n",
              result.current.candidate.nmse(), result.older.candidate.nmse());
}
