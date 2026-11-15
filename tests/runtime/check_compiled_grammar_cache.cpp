#include "server/compiled_grammar_cache.h"

#include <cassert>
#include <thread>
#include <vector>

using luce::common::CompiledGrammarCache;

int main() {
    const std::string a = "root ::= \"ab\"\n";
    const std::string b = "root ::= \"xy\"\n";
    std::string error;
    CompiledGrammarCache cache;
    auto first = cache.get(a, error);
    assert(first && error.empty());
    first->accept_bytes("a");
    auto second = cache.get(a, error);
    assert(second && &first->rules() == &second->rules());
    second->accept_bytes("ab");
    assert(second->can_end() && !first->can_end());
    first->accept_bytes("b");
    assert(first->can_end());
    auto third = cache.get(a, error);
    third->accept_bytes("ab");
    assert(third->can_end());
    assert(cache.stats().hits == 2 && cache.stats().misses == 1);

    // A partial UTF-8 token belongs only to its request's matcher.
    auto utf8_first = cache.get("root ::= \"é\"\n", error);
    utf8_first->accept_bytes(std::string(1, char(0xc3)));
    auto utf8_second = cache.get("root ::= \"é\"\n", error);
    assert(utf8_first->partial().n_remain == 1);
    assert(utf8_second->partial().n_remain == 0);
    utf8_second->accept_bytes("é");
    assert(utf8_second->can_end());
    utf8_first->accept_bytes(std::string(1, char(0xa9)));
    assert(utf8_first->can_end());

    // Different generated tool opener/schema text must never collide.
    auto other = cache.get(b, error);
    other->accept_bytes("ab");
    assert(other->dead());
    assert(!cache.get("root ::= unknown\n", error) && !error.empty());
    assert(cache.stats().entries == 3);
    assert(cache.get(a, error) && error.empty());

    CompiledGrammarCache concurrent;
    std::vector<std::thread> threads;
    for (int i = 0; i < 12; ++i) threads.emplace_back([&] {
        std::string local_error;
        auto m = concurrent.get(a, local_error);
        assert(m && local_error.empty());
        m->accept_bytes("ab");
        assert(m->can_end());
    });
    for (auto & t : threads) t.join();
    assert(concurrent.stats().misses == 1 && concurrent.stats().hits == 11);

    CompiledGrammarCache::Limits limits;
    limits.entries = 1;
    CompiledGrammarCache bounded(limits);
    assert(bounded.get(a, error));
    assert(bounded.get(b, error));
    assert(bounded.stats().entries == 1);
    assert(bounded.get(a, error));
    assert(bounded.stats().misses == 3); // first entry was evicted

    limits.entries = 32;
    limits.source_bytes = a.size();
    CompiledGrammarCache source_bound(limits);
    assert(source_bound.get(a, error));
    assert(source_bound.get(b, error));
    assert(source_bound.stats().entries == 1);
    assert(source_bound.stats().source_bytes <= limits.source_bytes);

    limits.entry_source_bytes = 1;
    CompiledGrammarCache oversized(limits);
    assert(oversized.get(a, error) && oversized.get(a, error));
    assert(oversized.stats().entries == 0 && oversized.stats().misses == 2);

    limits.entry_source_bytes = 1024;
    limits.compiled_bytes = 1;
    CompiledGrammarCache compiled_bound(limits);
    assert(compiled_bound.get(a, error));
    assert(compiled_bound.stats().entries == 0);

    // Returned matchers own immutable rules independently of cache lifetime.
    auto surviving = [&] {
        CompiledGrammarCache temporary;
        return temporary.get(a, error);
    }();
    surviving->accept_bytes("ab");
    assert(surviving->can_end());
}
