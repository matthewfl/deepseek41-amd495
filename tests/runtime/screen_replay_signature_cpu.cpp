#include "eager-signature-buffer.h"
#include "eager-signature-block.h"
#include <array>
#include <vector>
#include <cstdint>
#include <cassert>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <random>
struct Node {
    uint64_t address, data, buffer, extra, type, op, flags;
    std::array<uint64_t, 4> ne, nb;
    std::array<uint8_t, 64> params, name;
};
template <bool Fast = false, class Emit> bool serialize(const std::vector<Node> &nodes, Emit emit) {
    auto bytes = [&](const void *p, size_t n) { return emit(p, n); };
    auto number = [&](uint64_t v) {
        uint8_t encoded[10];
        size_t n = 0;
        do {
            encoded[n] = uint8_t(v & 127);
            v >>= 7;
            if (v)
                encoded[n] |= 128;
            ++n;
        } while (v);
        return bytes(encoded, n);
    };
    [[maybe_unused]] auto pointer = [&](const void *p) {
        return number(uint64_t(reinterpret_cast<uintptr_t>(p)));
    };
    // Reversible zero compression, including bytes after a name's first NUL.
    // Mode0 records the complete nonzero prefix; mode1 records a 64-bit byte
    // bitmap plus all nonzero bytes. Neither format hashes or rounds values.
    auto block64 = [&](const void *data) {
        if constexpr(Fast)return ggml_eager_signature_block64(data,number,bytes);
        const auto *p = static_cast<const uint8_t *>(data);
        size_t prefix = 0, count = 0;
        uint64_t mask = 0;
        for (size_t i = 0; i < 64; ++i)
            if (p[i]) {
                prefix = i + 1;
                ++count;
                mask |= uint64_t(1) << i;
            }
        const size_t prefix_bytes = (prefix == 64 ? 2 : 1) + prefix;
        if (prefix_bytes <= 9 + count)
            return number(prefix * 2) && bytes(p, prefix);
        if (!number(1) || !bytes(&mask, sizeof(mask)))
            return false;
        for (size_t i = 0; i < 64; ++i)
            if (p[i] && !bytes(p + i, 1))
                return false;
        return true;
    };

    for (const auto &t : nodes) {
        if (!number(t.address) || !number(1) || !number(t.data) || !number(t.buffer) ||
            !number(t.extra) || !number(t.type) || !number(t.op) || !number(t.flags))
            return false;
        for (auto v : t.ne)
            if (!number(v))
                return false;
        for (auto v : t.nb)
            if (!number(v))
                return false;
        if (!block64(t.params.data()) || !number(0) || !number(0) || !block64(t.name.data()))
            return false;
        // Two prior/source identities, already visited by the metadata traversal.
        if (!number(3) || !number(t.address - 400) || !number(0) || !number(t.address - 800) ||
            !number(0))
            return false;
    }
    return true;
}
struct Matcher {
    const std::array<std::vector<uint8_t>, 6> &slots;
    std::array<bool, 6> matches{true, true, true, true, true, true};
    size_t at = 0, calls = 0;
    uint64_t mask = 63;
    bool baseline(const void *p, size_t n) {
        ++calls;
        for (int i = 0; i < 6; ++i)
            if (matches[i]) {
                const auto &s = slots[i];
                if (at > s.size() || n > s.size() - at || std::memcmp(s.data() + at, p, n))
                    matches[i] = false;
            }
        at += n;
        return true;
    }
    bool active(const void *p, size_t n) {
        ++calls;
        auto live = mask;
        while (live) {
            const int i = __builtin_ctzll(live);
            live &= live - 1;
            const auto &s = slots[i];
            if (at > s.size() || n > s.size() - at || std::memcmp(s.data() + at, p, n))
                mask &= ~(uint64_t(1) << i);
        }
        at += n;
        return true;
    }
    uint64_t result() const {
        uint64_t r = 0;
        for (int i = 0; i < 6; ++i)
            if (matches[i] && at == slots[i].size())
                r |= uint64_t(1) << i;
        return r;
    }
};
int main() {
    // Full stream oracle, including unaligned block data, sparse tails,
    // mode-choice boundaries, zero/dense/random bytes and embedded NUL names.
    std::mt19937 block_rng(9127);
    std::vector<Node> oracle_nodes(1);
    for(int trial=0;trial<10000;++trial) {
        for(auto *block:{&oracle_nodes[0].params,&oracle_nodes[0].name})
            for(size_t i=0;i<64;++i)
                (*block)[i]=trial<64?(i==size_t(trial)?1:0):
                    trial<128?(i<size_t(trial-64)?uint8_t(i+1):0):
                    uint8_t(block_rng()%((trial%3)?256:2));
        std::vector<uint8_t> old_bytes,new_bytes;
        assert(serialize(oracle_nodes,[&](const void*p,size_t n){
            const auto*b=static_cast<const uint8_t*>(p);old_bytes.insert(old_bytes.end(),b,b+n);return true;}));
        assert(serialize<true>(oracle_nodes,[&](const void*p,size_t n){
            const auto*b=static_cast<const uint8_t*>(p);new_bytes.insert(new_bytes.end(),b,b+n);return true;}));
        assert(old_bytes==new_bytes);
    }
    int failures=0;
    assert(!ggml_eager_signature_block64(oracle_nodes[0].params.data(),
        [&](uint64_t){++failures;return false;},[](const void*,size_t){assert(false);return true;}));
    assert(failures==1);

    std::mt19937_64 rng(41);
    volatile uint64_t sink = 0;
    for (int count : {5000, 7000}) {
        std::vector<Node> nodes(count);
        for (int i = 0; i < count; ++i) {
            auto &t = nodes[i];
            t.address = 0x70000000ull + i * 400;
            t.data = 0x80000000ull + i * 1024;
            t.buffer = 0x90000000;
            t.extra = 0;
            t.type = i % 40;
            t.op = i % 80;
            t.flags = i % 3;
            t.ne = {5120, 3, 1, 1};
            t.nb = {4, 20480, 61440, 61440};
            t.params.fill(0);
            t.name.fill(0);
            std::memcpy(t.params.data(), &i, 4);
            snprintf((char *)t.name.data(), 64, "layer_%d_projection_%d", i / 120, i % 120);
        }
        std::vector<uint8_t> canonical;
        assert(serialize(nodes, [&](const void *p, size_t n) {
            auto *b = (const uint8_t *)p;
            canonical.insert(canonical.end(), b, b + n);
            return true;
        }));
        // Byte oracle includes zero chunks, boundary chunks, long chunks, every
        // serialized metadata bytes, truncation and appended bytes.
        for (int trial = 0; trial < 1000; ++trial) {
            std::vector<uint8_t> actual;
            ggml_eager_signature_buffer buffered([&](const void *p, size_t n) {
                auto *b = (const uint8_t *)p;
                actual.insert(actual.end(), b, b + n);
                return true;
            });
            size_t at = 0;
            while (at < canonical.size()) {
                size_t n = std::min(canonical.size() - at, size_t(rng() % 4097));
                assert(buffered.write(canonical.data() + at, n));
                at += n;
            }
            assert(buffered.flush());
            assert(actual == canonical);
        }
        std::array<std::vector<uint8_t>, 6> slots;
        for (auto &s : slots)
            s = canonical;
        // Mutate every field class plus late bytes and length; all encodings keep
        // exactly the baseline acceptance mask, including duplicate true matches.
        for (int trial = 0; trial < 300; ++trial) {
            for (auto &s : slots) {
                s = canonical;
                if (rng() % 3) {
                    auto pos = rng() % s.size();
                    s[pos] ^= uint8_t(1u << (rng() % 8));
                }
                if (rng() % 7 == 0)
                    s.resize(s.size() - 1);
                if (rng() % 11 == 0)
                    s.push_back(0);
            }
            Matcher a{slots}, b{slots}, c{slots}, d{slots};
            assert(serialize(nodes, [&](const void *p, size_t n) { return a.baseline(p, n); }));
            assert(serialize(nodes, [&](const void *p, size_t n) { return b.active(p, n); }));
            ggml_eager_signature_buffer buf(
                [&](const void *p, size_t n) { return c.baseline(p, n); });
            assert(serialize(nodes, [&](const void *p, size_t n) { return buf.write(p, n); }) &&
                   buf.flush());
            for (int i = 0; i < 6; ++i)
                b.matches[i] = (b.mask >> i) & 1;
            assert(a.result() == b.result());
            assert(a.result() == c.result());
            bool any = true;
            ggml_eager_signature_buffer mixed([&](const void *p, size_t n) {
                d.baseline(p, n);
                any = std::any_of(d.matches.begin(), d.matches.end(), [](bool x) { return x; });
                return true;
            });
            assert(serialize(nodes,
                             [&](const void *p, size_t n) {
                                 if (!any) {
                                     d.at += n;
                                     return true;
                                 }
                                 return mixed.write(p, n);
                             }) &&
                   mixed.flush());
            assert(a.result() == d.result());
        }
        for (bool miss : {false, true}) {
            for (int i = 0; i < 6; ++i) {
                slots[i] = canonical;
                if (i != 4 || miss)
                    slots[i][i * 97] ^= 1;
            }
            std::array<std::vector<double>, 4> timings;
            std::array<size_t, 4> counts{};
            for (int repeat = 0; repeat < 31; ++repeat)
                for (int order = 0; order < 4; ++order) {
                    const int mode = (repeat + order) % 4;
                    Matcher m{slots};
                    auto begin = std::chrono::steady_clock::now();
                    if (mode == 0)
                        assert(serialize(
                            nodes, [&](const void *p, size_t n) { return m.baseline(p, n); }));
                    if (mode == 1)
                        assert(serialize(nodes,
                                         [&](const void *p, size_t n) { return m.active(p, n); }));
                    if (mode == 2) {
                        ggml_eager_signature_buffer b(
                            [&](const void *p, size_t n) { return m.baseline(p, n); });
                        assert(serialize(nodes,
                                         [&](const void *p, size_t n) { return b.write(p, n); }) &&
                               b.flush());
                    }
                    if (mode == 3) {
                        ggml_eager_signature_buffer b([&](const void *p,size_t n){return m.baseline(p,n);});
                        assert(serialize<true>(nodes,[&](const void *p,size_t n){return b.write(p,n);}) && b.flush());
                        assert(m.result()==(miss?0:16));
                    }
                    auto end = std::chrono::steady_clock::now();
                    sink = sink + m.at;
                    counts[mode] = m.calls;
                    timings[mode].push_back(
                        std::chrono::duration<double, std::milli>(end - begin).count());
                }
            for (int mode = 0; mode < 4; ++mode) {
                auto &times = timings[mode];
                std::sort(times.begin(), times.end());
                printf("nodes=%d bytes=%zu miss=%d mode=%d median_ms=%.6f calls=%zu\n", count,
                       canonical.size(), miss, mode, times[15], counts[mode]);
            }
        }
    }
    // Sink failure must be sticky and final partial chunks must not disappear.
    int calls = 0;
    ggml_eager_signature_buffer fail([&](const void *, size_t) {
        ++calls;
        return false;
    });
    std::array<char, 4096> x{};
    assert(!fail.write(x.data(), x.size()));
    assert(!fail.flush());
    assert(!fail.write(x.data(), 1));
    assert(calls == 1);
    int final_calls = 0;
    ggml_eager_signature_buffer final_fail([&](const void *, size_t) {
        ++final_calls;
        return false;
    });
    assert(final_fail.write(x.data(), 1));
    assert(!final_fail.flush());
    assert(final_calls == 1);
    puts("PASS exact stream/matching oracle and sticky failure");
    return sink == 0;
}
