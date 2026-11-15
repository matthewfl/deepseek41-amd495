#pragma once

#include "common/gbnf.h"

#include <list>
#include <mutex>

namespace luce::common {

// Cache pristine matchers only. Each caller gets its own stacks/UTF-8 state;
// Matcher copies share only immutable rules. Grammars contain no vocabulary
// identity: token decoding remains in the request's ConstraintVocab.
// The exact generated text includes schema ordering and tool-call openers.
class CompiledGrammarCache {
public:
    struct Limits {
        size_t entries = 32;
        size_t source_bytes = 512 * 1024;
        size_t entry_source_bytes = 64 * 1024;
        // Bounds retained rule/stack vector payloads, in addition to source.
        size_t compiled_bytes = 1024 * 1024;
    };
    struct Stats {
        size_t hits = 0, misses = 0, entries = 0;
        size_t source_bytes = 0, compiled_bytes = 0;
    };

    CompiledGrammarCache() = default;
    explicit CompiledGrammarCache(Limits limits) : limits_(limits) {}

    std::unique_ptr<gbnf::Matcher> get(const std::string & text,
                                      std::string & error) {
        error.clear();
        // Oversized inputs are still accepted by the existing compiler, but
        // cannot evict useful entries or retain a giant schema in this cache.
        if (!limits_.entries || text.size() > limits_.entry_source_bytes ||
            text.size() > limits_.source_bytes) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                ++stats_.misses;
            }
            return gbnf::Matcher::compile(text, "root", error);
        }
        // Serialize compilation too: concurrent identical requests compile
        // once, without an unbounded collection of in-flight cache entries.
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->text != text) continue;
            ++stats_.hits;
            entries_.splice(entries_.begin(), entries_, it);
            return std::make_unique<gbnf::Matcher>(*entries_.front().matcher);
        }
        ++stats_.misses;
        auto matcher = gbnf::Matcher::compile(text, "root", error);
        if (!matcher) return nullptr; // Invalid client inputs are not retained.
        size_t compiled = matcher->rules().capacity() * sizeof(gbnf::Rule) +
                          matcher->stacks().capacity() * sizeof(gbnf::Stack);
        for (const auto & rule : matcher->rules())
            compiled += rule.capacity() * sizeof(gbnf::Element);
        for (const auto & stack : matcher->stacks())
            compiled += stack.capacity() * sizeof(const gbnf::Element *);
        if (compiled > limits_.compiled_bytes) return matcher;
        while (!entries_.empty() && (entries_.size() >= limits_.entries ||
                stats_.source_bytes + text.size() > limits_.source_bytes ||
                stats_.compiled_bytes + compiled > limits_.compiled_bytes)) {
            stats_.source_bytes -= entries_.back().text.size();
            stats_.compiled_bytes -= entries_.back().compiled;
            entries_.pop_back();
        }
        entries_.push_front({text, std::make_unique<gbnf::Matcher>(*matcher), compiled});
        stats_.source_bytes += text.size();
        stats_.compiled_bytes += compiled;
        return matcher;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        auto result = stats_;
        result.entries = entries_.size();
        return result;
    }

private:
    struct Entry {
        std::string text;
        std::unique_ptr<gbnf::Matcher> matcher;
        size_t compiled;
    };
    Limits limits_;
    mutable std::mutex mu_;
    std::list<Entry> entries_;
    Stats stats_;
};

} // namespace luce::common
