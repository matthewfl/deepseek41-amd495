#include "server/disk_kv_block_store.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <unistd.h>

using namespace luce::common;
namespace fs = std::filesystem;
static void fails(const std::function<void()> &f) {
    bool failed = false;
    try {
        f();
    } catch (const std::runtime_error &) {
        failed = true;
    }
    assert(failed);
}
int main() {
    char path[] = "/tmp/ds41-blocks-XXXXXX";
    assert(::mkdtemp(path));
    struct Cleanup {
        const char *p;
        ~Cleanup() { fs::remove_all(p); }
    } cleanup{path};
    DiskKvBlockStore store(path);
    std::vector<uint8_t> prefix(65536, 17), left(16384, 23), right(16384, 37);
    auto p = store.put(prefix.data(), prefix.size());
    assert(p.id.size() == 64);
    // Both branches own the shared object directly, not by an ancestor handle.
    auto l = store.put(left.data(), left.size(), false),
         r = store.put(right.data(), right.size(), false);
    store.sync();
    auto reused = store.put(prefix.data(), prefix.size());
    assert(reused.id == p.id);
    assert(store.bytes_on_disk() == prefix.size() + left.size() + right.size());
    assert(store.read(p) == prefix && store.read(l) == left && store.read(r) == right);
    auto empty = store.put(nullptr, 0);
    assert(empty.id == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(store.read(empty).empty());
    fails([&] { store.read({"../evil", 10}); });
    fails([&] { store.read({p.id, p.bytes + 1}); });
    // Deleting parent/left manifests preserves child reconstruction from refs.
    std::ofstream(fs::path(store.directory()) / (p.id + ".blk.tmp-crashed")) << "partial";
    std::ofstream(fs::path(store.directory()) / "unrelated-file") << "keep";
    auto collected = store.collect({p.id, r.id});
    assert(collected.removed_objects == 3); // left, empty, abandoned temporary
    assert(collected.live_bytes == prefix.size() + right.size());
    DiskKvBlockStore reopened(path);
    auto rebuilt = reopened.read(p);
    auto suffix = reopened.read(r);
    rebuilt.insert(rebuilt.end(), suffix.begin(), suffix.end());
    assert(rebuilt.size() == 81920 && rebuilt.front() == 17 && rebuilt.back() == 37);
    assert(fs::exists(fs::path(store.directory()) / "unrelated-file"));
    // Integrity includes bytes, not just matching filename and length.
    auto object = fs::path(store.directory()) / (p.id + ".blk");
    {
        std::fstream f(object, std::ios::in | std::ios::out | std::ios::binary);
        f.put('X');
    }
    fails([&] { reopened.read(p); });
    assert(reopened.put(prefix.data(), prefix.size()).id == p.id);
    assert(reopened.read(p) == prefix); // a subsequent save repairs corruption
    fs::resize_file(object, 3);
    fails([&] { reopened.read(p); });
    fails([&] { reopened.collect({"invalid"}); });
    assert(fs::exists(object)); // invalid GC input must not partially collect
    auto final = reopened.collect({});
    assert(final.removed_objects == 2);
    assert(reopened.bytes_on_disk() == 0);
    std::cout << "shared disk KV blocks: PASS\n";
}
