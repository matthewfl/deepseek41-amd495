#include "server/prefix_token_trie.h"
#include <cassert>
#include <map>
#include <random>
using luce::common::PrefixTokenTrie;
int main() {
    PrefixTokenTrie trie;
    trie.insert({1, 2, 3}, 1);
    trie.insert({1, 2, 3, 4, 5}, 2);
    trie.insert({1, 2, 8, 9}, 3);
    assert((trie.prefixes({1, 2, 3, 4, 5, 6}) == std::vector<uint64_t>{1, 2}));
    assert(trie.prefixes({1, 2, 4}).empty());
    assert(trie.erase(1));
    assert((trie.prefixes({1, 2, 3, 4, 5, 6}) == std::vector<uint64_t>{2}));
    assert(trie.erase(2));
    assert((trie.prefixes({1, 2, 8, 9}) == std::vector<uint64_t>{3}));
    assert(!trie.erase(404));
    assert(trie.erase(3));
    std::mt19937 random(2026);
    std::map<std::vector<int32_t>, uint64_t> reference;
    for (uint64_t id = 4; id < 2000; ++id) {
        std::vector<int32_t> key(1 + random() % 30);
        for (auto &token : key)
            token = int32_t(random() % 5);
        auto old = reference.find(key);
        if (old != reference.end())
            trie.erase(old->second);
        reference[key] = id;
        trie.insert(key, id);
        std::vector<uint64_t> expected;
        for (size_t n = 1; n <= key.size(); ++n) {
            auto found = reference.find(std::vector<int32_t>(key.begin(), key.begin() + n));
            if (found != reference.end())
                expected.push_back(found->second);
        }
        assert(trie.prefixes(key) == expected);
        if (id % 5 == 0) {
            auto victim = reference.begin();
            assert(trie.erase(victim->second));
            reference.erase(victim);
        }
    }
}
