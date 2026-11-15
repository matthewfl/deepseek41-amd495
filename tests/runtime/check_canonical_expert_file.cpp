#include "common/canonical_expert_file.h"
#include "common/pinned_shared_owner.h"
#include "deepseek4/adaptive_compact_capacity.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
using namespace luce::common;
using luce::deepseek4::compact_incumbent_version_matches;
int main() {
  char path[] = "/tmp/ds41-canonical-XXXXXX";
  int fd = mkstemp(path);
  assert(fd >= 0);
  std::array<unsigned char, 96> bytes{};
  for (size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = unsigned(i);
  assert(write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()));
  auto pool = PinnedOwnerPool::create(1u << 20);
  std::vector<CanonicalExpertFile::LayerSpec> specs{{2, 2, {16, 24, 8}, {0, 32, 80}, {0, 0, 0}}};
  auto file = pinned_shared_owner<CanonicalExpertFile>(pool, fd, specs, pool);
  std::shared_ptr<const CanonicalExpertFile> incumbent = file;
  constexpr uint64_t captured_version = 5;
  incumbent->validate_geometry(2, 1, {16, 24, 8});
  // No physical group or device pointer exists: actual reads target only this
  // caller-provided bounded scratch span, as in the admitted quantizer arena.
  std::array<unsigned char, 24> scratch{};
  close(fd);
  file.reset(); // Retained canonical lease owns its independent FD.
  incumbent->read(2, 1, 1, scratch.data(), scratch.size());
  assert(std::memcmp(scratch.data(), bytes.data() + 56, scratch.size()) == 0);
  assert(compact_incumbent_version_matches(captured_version, 5, 16));
  assert(!compact_incumbent_version_matches(captured_version, 6, 16));
  assert(!compact_incumbent_version_matches(captured_version, 5, 4));
  assert(!compact_incumbent_version_matches(captured_version, 5, 1));
  // A single-copy IQ1 canonical source cannot be read using the old IQ2/Q2
  // decoder's byte geometry, even though its duplicated FD remains alive.
  bool wrong_codec = false;
  try {
    incumbent->validate_geometry(2, 1, {66, 66, 84});
  } catch (const std::invalid_argument &) {
    wrong_codec = true;
  }
  assert(wrong_codec);
  bool failed = false;
  try {
    incumbent->read(2, 2, 1, scratch.data(), scratch.size());
  } catch (...) {
    failed = true;
  }
  assert(failed);
  failed = false;
  try {
    incumbent->read(2, 1, 1, scratch.data(), scratch.size() - 1);
  } catch (...) {
    failed = true;
  }
  assert(failed);
  fd = open(path, O_RDWR);
  assert(fd >= 0);
  const unsigned char changed = 211;
  assert(pwrite(fd, &changed, 1, 0) == 1);
  struct timespec times[2]{{12345, 0}, {12345, 0}};
  assert(futimens(fd, times) == 0);
  failed = false;
  try {
    incumbent->read(2, 1, 1, scratch.data(), scratch.size());
  } catch (const std::runtime_error &) {
    failed = true;
  }
  assert(failed);
  close(fd);
  unlink(path);
  std::cout << "PASS missing-resident-group canonical FD reads, retained owner, "
               "geometry/stale-version checks and changed-source rejection\n";
}
