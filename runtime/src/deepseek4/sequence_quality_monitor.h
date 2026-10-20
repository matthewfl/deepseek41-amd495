#pragma once
// CPU-only state/metrics for a GPU-owner-driven quality sentinel. This header
// never launches GPU work or invokes the CPU expert-maintenance callback.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace luce::deepseek4::sequence_quality {
struct Metrics {
  double kl = 0, tv = 0, nll = 0;
  bool top1 = false;
  size_t reference_winner_candidate_rank = 0, reference_winner_candidate_ties = 0;
  double reference_winner_probability = 0, candidate_reference_winner_probability = 0,
         candidate_winner_logit_gap = 0;
};
inline Metrics compare(const float *reference, const float *candidate, size_t n,
                       int teacher_token) {
  if (!reference || !candidate || n < 2 || teacher_token < 0 ||
      size_t(teacher_token) >= n)
    throw std::invalid_argument("sequence quality dimensions");
  double mr = -std::numeric_limits<double>::infinity(), mc = mr;
  size_t ar = 0, ac = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(reference[i]) || !std::isfinite(candidate[i]))
      throw std::runtime_error("sequence quality nonfinite logits");
    if (reference[i] > mr) {
      mr = reference[i];
      ar = i;
    }
    if (candidate[i] > mc) {
      mc = candidate[i];
      ac = i;
    }
  }
  double zr = 0, zc = 0;
  for (size_t i = 0; i < n; ++i) {
    zr += std::exp(double(reference[i]) - mr);
    zc += std::exp(double(candidate[i]) - mc);
  }
  const double lr = mr + std::log(zr), lc = mc + std::log(zc);
  Metrics out;
  out.top1 = ar == ac;
  out.nll = lc - candidate[size_t(teacher_token)];
  out.reference_winner_candidate_rank = 1;
  out.reference_winner_probability = std::exp(double(reference[ar]) - lr);
  out.candidate_reference_winner_probability = std::exp(double(candidate[ar]) - lc);
  out.candidate_winner_logit_gap = mc - candidate[ar];
  for (size_t i = 0; i < n; ++i) {
    out.reference_winner_candidate_rank += candidate[i] > candidate[ar];
    out.reference_winner_candidate_ties += candidate[i] == candidate[ar];
    const double pr = std::exp(double(reference[i]) - lr),
                 pc = std::exp(double(candidate[i]) - lc);
    out.kl += pr * ((double(reference[i]) - lr) - (double(candidate[i]) - lc));
    out.tv += std::abs(pr - pc) * .5;
  }
  out.kl = std::max(0., out.kl);
  return out;
}
struct RowIdentity {
  std::string case_id;
  uint32_t step = 0;
  bool decode = false;
};
struct Result {
  uint64_t precision_epoch = 0;
  std::string teacher_hash, source_identity, runtime_configuration,
      precision_manifest, reference_identity;
  std::vector<Metrics> rows;
  bool complete = false;
};
struct CopyQualityResult { Result operator()(const Result &r)const{return r;} };
// Copy may allocate. The serving gate must remain closed until the immutable
// snapshot is owned successfully. Optional Copy is solely a CPU fault-test seam.
template<class Gate,class Copy=CopyQualityResult>
inline void initialize_startup_anchor(std::optional<Result>&anchor,
    const Result&completed,Gate open_gate,Copy copy={}) {
  if(anchor || !completed.complete || completed.rows.empty() || completed.rows.size()>512)
    throw std::logic_error("invalid startup quality anchor initialization");
  anchor.emplace(copy(completed));
  open_gate();
}
struct Policy {
  // Explicit caller-owned tolerances. No undisclosed automatic quality
  // threshold.
  double mean_kl_allowance = 0, case_kl_allowance = 0, mean_nll_allowance = 0;
  void validate() const {
    for (double x : {mean_kl_allowance, case_kl_allowance, mean_nll_allowance})
      if (!std::isfinite(x) || x < 0)
        throw std::invalid_argument("sequence quality policy");
  }
};
// Optional explicit policy; no inferred tolerance or automatic relaxation.
// A supplied getter keeps configuration parsing CPU-testable without process env.
template<class Getter> Policy explicit_policy(Getter get) {
  Policy out;
  auto read=[&](const char *key,double &value) {
    const char *text=get(key);
    if(!text)return;
    if(!*text)throw std::invalid_argument(std::string("empty quality allowance: ")+key);
    errno=0;char *end=nullptr;double parsed=std::strtod(text,&end);
    if(errno || end==text || *end || !std::isfinite(parsed) || parsed<0)
      throw std::invalid_argument(std::string("invalid quality allowance: ")+key);
    value=parsed;
  };
  read("LUCE_DS41_SEQUENCE_MEAN_KL_ALLOWANCE",out.mean_kl_allowance);
  read("LUCE_DS41_SEQUENCE_CASE_KL_ALLOWANCE",out.case_kl_allowance);
  read("LUCE_DS41_SEQUENCE_MEAN_NLL_ALLOWANCE",out.mean_nll_allowance);
  out.validate();return out;
}
struct Verdict {
  bool rollback_requested = false;
  double before_kl = 0, after_kl = 0, before_nll = 0, after_nll = 0;
  std::vector<std::string> regressed_cases;
};
inline Verdict assess(const Result &before, const Result &after,
                      const std::vector<RowIdentity> &ids,
                      const Policy &policy) {
  policy.validate();
  if (!before.complete || !after.complete || ids.empty() || ids.size() > 512 ||
      before.rows.size() != ids.size() || after.rows.size() != ids.size() ||
      before.teacher_hash.empty() ||
      before.teacher_hash != after.teacher_hash ||
      before.source_identity != after.source_identity ||
      before.reference_identity != after.reference_identity ||
      before.runtime_configuration != after.runtime_configuration ||
      before.precision_epoch >= after.precision_epoch)
    throw std::invalid_argument("unpaired sequence quality epochs/provenance");
  Verdict out;
  std::map<std::string, std::pair<double, size_t>> cases;
  for (size_t i = 0; i < ids.size(); ++i) {
    const auto &b = before.rows[i];
    const auto &a = after.rows[i];
    for (double x : {b.kl, a.kl, b.nll, a.nll, b.tv, a.tv})
      if (!std::isfinite(x) || x < 0)
        throw std::invalid_argument("sequence quality invalid metrics");
    out.before_kl += b.kl;
    out.after_kl += a.kl;
    out.before_nll += b.nll;
    out.after_nll += a.nll;
    auto &c = cases[ids[i].case_id];
    c.first += a.kl - b.kl;
    ++c.second;
  }
  for (double *x :
       {&out.before_kl, &out.after_kl, &out.before_nll, &out.after_nll})
    *x /= ids.size();
  for (const auto &[name, c] : cases)
    if (c.first / c.second > policy.case_kl_allowance)
      out.regressed_cases.push_back(name);
  out.rollback_requested =
      !out.regressed_cases.empty() ||
      out.after_kl - out.before_kl > policy.mean_kl_allowance ||
      out.after_nll - out.before_nll > policy.mean_nll_allowance;
  return out;
}
struct AnchoredVerdict {
  Verdict paired, anchor;
  bool rollback_requested=false;
};
inline AnchoredVerdict assess_anchored(const Result &startup_anchor,
    const Result &previous,const Result &candidate,
    const std::vector<RowIdentity>&ids,const Policy&policy) {
  if(startup_anchor.precision_epoch>previous.precision_epoch)
    throw std::invalid_argument("startup anchor newer than accepted baseline");
  AnchoredVerdict out;
  out.paired=assess(previous,candidate,ids,policy);
  out.anchor=assess(startup_anchor,candidate,ids,policy);
  out.rollback_requested=out.paired.rollback_requested || out.anchor.rollback_requested;
  return out;
}
// Small owner-thread state machine. The owner must retain previous preferred
// payload leases and a pinned reference set while this job is pending. It must
// freeze the publication epoch, use private KV, and cancel before foreground.
struct OwnerLease {
  // Both tokens are obtained and released on the inference owner thread.
  // Freeze must support native4 overlays AND learned/canonical16 fallback,
  // retain their payload/group owners, and suppress publication/policy changes.
  std::shared_ptr<const void> publication_freeze;
  std::shared_ptr<void> foreground_activity;
  uint64_t cancellation_generation = 0;
  OwnerLease() = default;
  OwnerLease(std::shared_ptr<const void> f, std::shared_ptr<void> a, uint64_t g)
      : publication_freeze(std::move(f)), foreground_activity(std::move(a)),
        cancellation_generation(g) {}
  OwnerLease(OwnerLease &&other) noexcept = default;
  OwnerLease &operator=(OwnerLease &&other) noexcept {
    if (this != &other) {
      release();
      publication_freeze = std::move(other.publication_freeze);
      foreground_activity = std::move(other.foreground_activity);
      cancellation_generation = other.cancellation_generation;
    }
    return *this;
  }
  OwnerLease(const OwnerLease &) = delete;
  void release() {
    publication_freeze.reset();
    foreground_activity.reset();
  }
  ~OwnerLease() { release(); }
};
class Monitor {
  OwnerLease owner_;
  Result current_;
  size_t expected_ = 0;
  uint64_t cancellation_generation_ = 0;

public:
  bool pending() const { return expected_ != 0; }
  size_t next_row() const { return current_.rows.size(); }
  void begin(Result identity, size_t rows, OwnerLease owner) {
    if (pending() || owner_.publication_freeze || !owner.publication_freeze ||
        !owner.foreground_activity || !identity.rows.empty() ||
        identity.complete || !rows || rows > 512 ||
        identity.teacher_hash.empty() || identity.source_identity.empty() ||
        identity.runtime_configuration.empty() ||
        identity.precision_manifest.empty())
      throw std::invalid_argument("sequence quality admission/identity");
    identity.rows.reserve(
        rows); // No partial admitted state on allocation failure.
    current_ = std::move(identity);
    expected_ = rows;
    cancellation_generation_ = owner.cancellation_generation;
    owner_ = std::move(owner);
  }
  bool cancelled(uint64_t generation, unsigned foreground_count, bool pressure,
                 bool stopping = false, bool baseline_ready = true) const {
    // Exactly one activity belongs to us. A real queued request acquires the
    // second token (and changes generation) before reaching the owner queue.
    return !pending() || generation != cancellation_generation_ ||
           foreground_count != 1 || pressure || stopping || !baseline_ready;
  }
  void cancel() {
    current_ = Result{};
    expected_ = 0;
    // Cancellation does not release payload protection until GPU retirement.
  }
  void record(uint64_t epoch, size_t row, Metrics metrics) {
    if (!pending() || epoch != current_.precision_epoch ||
        row != current_.rows.size() || row >= expected_)
      throw std::runtime_error("sequence quality stale/out-of-order result");
    for (double x : {metrics.kl, metrics.tv, metrics.nll})
      if (!std::isfinite(x) || x < 0)
        throw std::runtime_error("sequence quality invalid result");
    current_.rows.push_back(metrics);
  }
  void release_after_retirement() {
    if (pending())
      throw std::logic_error("quality job still pending");
    owner_ = OwnerLease{};
  }
  Result finish() {
    if (!pending() || current_.rows.size() != expected_)
      throw std::runtime_error("sequence quality incomplete job");
    current_.complete = true;
    expected_ = 0;
    // Keep freeze/foreground through verdict, rollback, and private-cache
    // graph retirement. The owner explicitly releases them afterwards.
    return std::move(current_);
  }
};
} // namespace luce::deepseek4::sequence_quality
