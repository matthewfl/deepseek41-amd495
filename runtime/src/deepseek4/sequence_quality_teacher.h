#pragma once
// Background CPU loading/persistence only. Owner-GPU jobs receive already
// pinned reference rows; they never read files. Caller charges and supplies the
// arena.
#include "../common/official_fp4_index.h"
#include "sequence_quality_monitor.h"
#include <fcntl.h>
#include <filesystem>
#include <memory_resource>
#include <set>
#include <sstream>
#include <unistd.h>
namespace luce::deepseek4::sequence_quality {
struct TeacherRow {
  RowIdentity identity;
  std::vector<int32_t> prefix;
  int token = 0;
  std::pmr::vector<float> logits;
  explicit TeacherRow(std::pmr::memory_resource *r) : logits(r) {}
  TeacherRow(TeacherRow &&) = default;
  TeacherRow &operator=(TeacherRow &&) = default;
  TeacherRow(const TeacherRow &) = delete;
};
struct TeacherSet {
  // Declared first: keep the admitted pinned resource alive through all rows.
  std::shared_ptr<const void> arena_owner;
  std::string manifest_hash, source_identity;
  std::vector<TeacherRow> rows;
};
namespace detail {
inline void read_exact(const std::filesystem::path &path, void *dst,
                       size_t bytes) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0)
    throw std::runtime_error("teacher file open");
  try {
    struct stat before{}, after{};
    if (::fstat(fd, &before) || !S_ISREG(before.st_mode) ||
        before.st_size < 0 || size_t(before.st_size) != bytes)
      throw std::runtime_error("teacher exact regular-file size");
    ds41_official::detail::pread_exact(fd, dst, bytes, 0);
    if (::fstat(fd, &after) || before.st_dev != after.st_dev ||
        before.st_ino != after.st_ino || before.st_size != after.st_size ||
        before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
        before.st_mtim.tv_nsec != after.st_mtim.tv_nsec ||
        before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
        before.st_ctim.tv_nsec != after.st_ctim.tv_nsec)
      throw std::runtime_error("teacher source changed during read");
    ::close(fd);
  } catch (...) {
    ::close(fd);
    throw;
  }
}
inline std::vector<uint8_t> metadata(const std::filesystem::path &path) {
  const auto bytes = std::filesystem::file_size(path);
  if (bytes > 1 << 20)
    throw std::runtime_error("teacher metadata bound");
  std::vector<uint8_t> out(size_t(bytes), uint8_t{});
  read_exact(path, out.data(), out.size());
  return out;
}
inline std::string sha(const void *p, size_t n) {
  return ds41_official::detail::sha256(p, n);
}
} // namespace detail
inline TeacherSet load_teacher(const std::filesystem::path &root,
                               const std::string &source_identity,
                               const std::string &manifest_hash,
                               std::shared_ptr<const void> arena_owner,
                               std::pmr::memory_resource *arena,
                               size_t vocabulary = 129280) {
  if (!arena_owner || !arena || arena == std::pmr::get_default_resource() ||
      source_identity.size() != 64 || manifest_hash.size() != 64 ||
      vocabulary < 2 || vocabulary > 200000 ||
      std::filesystem::is_symlink(root))
    throw std::invalid_argument("teacher pinned admission/identity");
  const uint16_t endian = 1;
  if (*reinterpret_cast<const uint8_t *>(&endian) != 1)
    throw std::runtime_error("teacher requires little-endian float32");
  const auto bytes = detail::metadata(root / "manifest.json");
  if (detail::sha(bytes.data(), bytes.size()) != manifest_hash)
    throw std::runtime_error("teacher manifest hash");
  const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
  if (j.at("status") != "COMPLETE" ||
      j.at("source_identity") != source_identity || j.at("positions").empty() ||
      j.at("positions").size() > 64)
    throw std::runtime_error("teacher status/source/position bounds");
  const auto prefixes = detail::metadata(root / "token-prefixes.txt");
  if (detail::sha(prefixes.data(), prefixes.size()) !=
      j.at("token_prefixes_sha256").get<std::string>())
    throw std::runtime_error("teacher prefix file hash");
  std::istringstream lines(std::string(prefixes.begin(), prefixes.end()));
  TeacherSet out;
  out.arena_owner = std::move(arena_owner);
  out.manifest_hash = manifest_hash;
  out.source_identity = source_identity;
  std::set<std::string> seen_cases;
  for (const auto &p : j.at("positions")) {
    const size_t index = out.rows.size();
    if (p.at("index") != index || p.at("vocab_size") != vocabulary)
      throw std::runtime_error("teacher ordered vocabulary");
    TeacherRow row(arena);
    row.identity.case_id = p.at("case");
    row.identity.step = p.at("step");
    row.identity.decode = row.identity.step != 0;
    row.prefix = p.at("prefix_token_ids").get<std::vector<int32_t>>();
    row.token = p.at("reference_token");
    if (row.identity.case_id.empty() || row.prefix.empty() ||
        row.prefix.size() > 256 || row.token < 0 ||
        size_t(row.token) >= vocabulary)
      throw std::runtime_error("teacher row/token bounds");
    for (auto token : row.prefix)
      if (token < 0 || size_t(token) >= vocabulary)
        throw std::runtime_error("teacher prefix token bounds");
    std::string line;
    if (!std::getline(lines, line))
      throw std::runtime_error("teacher missing prefix");
    std::istringstream parser(line);
    std::vector<int32_t> exact;
    long long token;
    while (parser >> token) {
      if (token < 0 || size_t(token) >= vocabulary)
        throw std::runtime_error("teacher serialized token");
      exact.push_back(int32_t(token));
    }
    if (!parser.eof() || exact != row.prefix)
      throw std::runtime_error("teacher serialized prefix mismatch");
    if (row.identity.step == 0) {
      if (!seen_cases.insert(row.identity.case_id).second)
        throw std::runtime_error("teacher case repeats after reset");
    } else {
      if (out.rows.empty())
        throw std::runtime_error("teacher missing seed");
      const auto &previous = out.rows.back();
      if (previous.identity.case_id != row.identity.case_id ||
          row.identity.step != previous.identity.step + 1 ||
          row.prefix.size() != previous.prefix.size() + 1 ||
          row.prefix.back() != previous.token ||
          !std::equal(previous.prefix.begin(), previous.prefix.end(),
                      row.prefix.begin()))
        throw std::runtime_error("teacher continuation/token mismatch");
    }
    const auto name = p.at("logits_file").get<std::string>();
    if (name.empty() ||
        std::filesystem::path(name).filename().string() != name ||
        name == "." || name == "..")
      throw std::runtime_error("teacher file basename");
    row.logits.resize(vocabulary);
    detail::read_exact(root / name, row.logits.data(),
                       vocabulary * sizeof(float));
    if (detail::sha(row.logits.data(), row.logits.size() * sizeof(float)) !=
        p.at("logits_sha256").get<std::string>())
      throw std::runtime_error("teacher logits hash");
    for (float x : row.logits)
      if (!std::isfinite(x))
        throw std::runtime_error("teacher nonfinite logits");
    if (size_t(row.token) !=
        size_t(std::max_element(row.logits.begin(), row.logits.end()) -
               row.logits.begin()))
      throw std::runtime_error(
          "teacher recorded token is not greedy full-logit argmax");
    out.rows.push_back(std::move(row));
  }
  std::string extra;
  if (std::getline(lines, extra))
    throw std::runtime_error("teacher extra prefixes");
  return out;
}
inline nlohmann::json result_json(const Result &r) {
  nlohmann::json rows = nlohmann::json::array();
  for (const auto &m : r.rows)
    rows.push_back(
        {{"kl", m.kl}, {"tv", m.tv}, {"nll", m.nll}, {"top1", m.top1},
         {"reference_winner_candidate_rank", m.reference_winner_candidate_rank},
         {"reference_winner_candidate_ties", m.reference_winner_candidate_ties},
         {"reference_winner_probability", m.reference_winner_probability},
         {"candidate_reference_winner_probability", m.candidate_reference_winner_probability},
         {"candidate_winner_logit_gap", m.candidate_winner_logit_gap}});
  return {{"schema", 1},
          {"complete", r.complete},
          {"precision_epoch", r.precision_epoch},
          {"teacher_manifest_sha256", r.teacher_hash},
          {"official_source_identity", r.source_identity},
          {"runtime_configuration", r.runtime_configuration},
          {"precision_manifest", r.precision_manifest},
          {"immutable_reference_identity", r.reference_identity},
          {"rows", rows},
          {"reference_kind", "recorded-source-bound-official-encoding-teacher"},
          {"quality_approved", false}};
}
inline void persist_document(const std::filesystem::path &path,
                             const nlohmann::json &document) {
  // Run on a background persistence worker, NEVER inference owner/GPU thread.
  const auto text = document.dump();
  const auto temporary = path.string() + ".pending-" + std::to_string(getpid());
  int fd = ::open(temporary.c_str(),
                  O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0)
    throw std::runtime_error("sequence result temporary create");
  try {
    size_t done = 0;
    while (done < text.size()) {
      auto n = ::write(fd, text.data() + done, text.size() - done);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        throw std::runtime_error("sequence result write");
      done += size_t(n);
    }
    if (::fsync(fd))
      throw std::runtime_error("sequence result fsync");
    ::close(fd);
    fd = -1;
    // Atomic no-overwrite publication; a repeated epoch cannot replace
    // evidence.
    if (::link(temporary.c_str(), path.c_str()))
      throw std::runtime_error("sequence result publish");
    ::unlink(temporary.c_str());
    const auto parent = path.parent_path().empty() ? std::filesystem::path(".")
                                                   : path.parent_path();
    int dir =
        ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (dir < 0)
      throw std::runtime_error("sequence result directory");
    int status = ::fsync(dir);
    ::close(dir);
    if (status)
      throw std::runtime_error("sequence result directory fsync");
  } catch (...) {
    if (fd >= 0)
      ::close(fd);
    ::unlink(temporary.c_str());
    throw;
  }
}
inline void persist_result(const std::filesystem::path &path, const Result &r) {
  if (!r.complete || r.rows.empty() || r.rows.size() > 512)
    throw std::invalid_argument("incomplete sequence result");
  persist_document(path, result_json(r));
}
inline Verdict persist_assessment(const std::filesystem::path &path,
                                  const Result &before, const Result &after,
                                  const std::vector<RowIdentity> &ids,
                                  const Policy &policy) {
  const auto verdict = assess(before, after, ids, policy);
  auto document = result_json(after);
  document["paired_before"] = result_json(before);
  document["policy"] = {{"mean_kl_allowance", policy.mean_kl_allowance},
                        {"case_kl_allowance", policy.case_kl_allowance},
                        {"mean_nll_allowance", policy.mean_nll_allowance}};
  document["rollback_requested"] = verdict.rollback_requested;
  document["regressed_cases"] = verdict.regressed_cases;
  document["action_scope"] =
      "Owner must verify exact current precision manifest before rollback; "
      "persisted decision is not an executable command";
  persist_document(path, document);
  return verdict;
}
inline AnchoredVerdict persist_anchored_assessment(const std::filesystem::path &path,
    const Result &startup_anchor,const Result &before,const Result &after,
    const std::vector<RowIdentity>&ids,const Policy&policy) {
  const auto verdict=assess_anchored(startup_anchor,before,after,ids,policy);
  auto document=result_json(after);
  document["paired_before"]=result_json(before);
  document["startup_anchor"]=result_json(startup_anchor);
  document["policy"]={{"mean_kl_allowance",policy.mean_kl_allowance},
      {"case_kl_allowance",policy.case_kl_allowance},{"mean_nll_allowance",policy.mean_nll_allowance}};
  auto summary=[](const Verdict&v){return nlohmann::json{
      {"rollback_requested",v.rollback_requested},{"regressed_cases",v.regressed_cases},
      {"before_mean_kl",v.before_kl},{"after_mean_kl",v.after_kl},
      {"before_mean_nll",v.before_nll},{"after_mean_nll",v.after_nll}};};
  document["paired_assessment"]=summary(verdict.paired);
  document["anchor_assessment"]=summary(verdict.anchor);
  document["rollback_requested"]=verdict.rollback_requested;
  auto regressed=verdict.paired.regressed_cases;
  for(const auto &name:verdict.anchor.regressed_cases)
    if(std::find(regressed.begin(),regressed.end(),name)==regressed.end())regressed.push_back(name);
  document["regressed_cases"]=regressed;
  document["assessment_scope"]="Both previous accepted and immutable startup anchor must pass the same explicit allowances; no cumulative tolerance ratchet";
  document["action_scope"]="Owner must verify current precision manifest; persisted assessment is not restart approval";
  persist_document(path,document);return verdict;
}
} // namespace luce::deepseek4::sequence_quality
