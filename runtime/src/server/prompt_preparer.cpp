// Prompt compression, view reuse and fallback policy. Kept separate from
// HTTP transport and the scheduler; the supported DS41 launch serves raw
// prompts, while legacy PFlash/FlowKV callers retain their existing behavior.
#include "prompt_preparer.h"

#include "admission.h"
#include "luce.h"
#include "prompt_normalize.h"
#include "pflash/pflash_fold.h"
#include "pflash/pflash_selection.h"
#include "pflash/pflash_request_probe.h"
#include "freeze_history.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace luce::common {
namespace http_detail {
PflashQueryWindow find_pflash_query_window(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & query,
        int max_tokens,
        int search_end,
        int search_begin,
        bool anchored) {
    PflashQueryWindow result;
    if (prompt.empty() || query.empty() || max_tokens < 1) return result;

    const int limit = search_end < 0
        ? (int) prompt.size()
        : (std::min)((int) prompt.size(), search_end);
    if (limit < 1 || search_begin < 0 || search_begin >= limit) return result;
    const int widest = (std::min)(max_tokens, (int) query.size());
    // For a short query, require all available tokens. For a normal query,
    // four matching suffix tokens are enough to tolerate a BPE boundary
    // difference without accidentally selecting a lone punctuation token.
    const int narrowest = (std::min)(4, widest);
    // A configured semantic boundary is the exact content end. Shorten only
    // the suffix width there; accepting an earlier occurrence would silently
    // turn a failed latest-user mapping into preceding context.
    if (search_end >= 0 && anchored) {
        const int bounded_widest = (std::min)(widest, limit - search_begin);
        for (int width = bounded_widest; width >= narrowest; --width) {
            const auto query_begin = query.end() - width;
            if (std::equal(query_begin, query.end(),
                           prompt.begin() + limit - width)) {
                result.end = limit;
                result.tokens = width;
                return result;
            }
        }
        return result;
    }
    // Unanchored: the latest occurrence of the (suffix-trimmed) query inside
    // [search_begin, limit). An explicit query may sit before trailing
    // instructions, so it is not required to end at the content boundary.
    // Its last token may also merge with what follows it in the prompt
    // (trailing whitespace before a newline), so up to two trailing query
    // tokens may be dropped; the untrimmed query is always preferred.
    const int floor = (std::max)(0, search_begin);
    const int max_trailing = (std::min)(2, (int) query.size() - narrowest);
    for (int drop = 0; drop <= max_trailing; ++drop) {
        const auto query_end = query.end() - drop;
        const int available = (int) query.size() - drop;
        const int drop_widest = (std::min)(max_tokens, available);
        for (int width = drop_widest; width >= narrowest; --width) {
            const auto query_begin = query_end - width;
            for (int end = limit; end - width >= floor; --end) {
                if (std::equal(query_begin, query_end,
                               prompt.begin() + end - width)) {
                    result.end = end;
                    result.tokens = width;
                    result.trailing_trimmed = drop;
                    return result;
                }
            }
        }
    }
    return result;
}

PflashQueryWindow pflash_tail_query_window(
        const std::vector<int32_t> & prompt,
        int max_tokens,
        int query_end,
        int query_begin) noexcept {
    PflashQueryWindow result;
    if (prompt.empty() || max_tokens < 1) return result;
    result.end = query_end < 0
        ? static_cast<int>(prompt.size())
        : query_end;
    if (result.end < 1 || result.end > static_cast<int>(prompt.size()) ||
        query_begin < 0 || query_begin >= result.end) {
        return {};
    }
    result.tokens = (std::min)(max_tokens, result.end - query_begin);
    return result;
}

PflashQueryHeadPlan pflash_query_head_plan(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt,
        int content_begin,
        int content_end,
        int head_cap,
        int tail_cap) {
    PflashQueryHeadPlan plan;
    if (content_begin < 0 || content_end <= content_begin ||
        content_end > (int) prompt.size() || head_cap < 2 || tail_cap < 2) {
        return plan;
    }
    std::string text;
    std::vector<size_t> offsets;
    offsets.reserve((size_t) (content_end - content_begin));
    for (int index = content_begin; index < content_end; ++index) {
        offsets.push_back(text.size());
        text += tokenizer.token_text(prompt[(size_t) index]);
    }
    const auto blocks = luce::pflash::pflash_query_blocks(text, {0, text.size()});
    plan.structured = blocks.structured;
    // A block this short is a stock line ("Here is the material.", "Answer
    // with the letter.") rather than the question.
    constexpr int kMinBlock = 16;
    const auto tokens_of = [&](luce::pflash::PFlashTextSpan span) {
        PFlashTokenSpan t = luce::pflash::pflash_text_to_token_span(offsets, span);
        return PFlashTokenSpan{t.begin + content_begin, t.end + content_begin};
    };
    // A block over its cap contributes its first and last cap/2 tokens.
    const auto pieces = [](PFlashTokenSpan block, int cap) {
        std::vector<PFlashTokenSpan> out;
        if (block.end - block.begin <= cap) {
            out.push_back(block);
        } else {
            out.push_back({block.begin, block.begin + cap / 2});
            out.push_back({block.end - cap / 2, block.end});
        }
        return out;
    };
    if (blocks.head.end > blocks.head.begin) {
        const PFlashTokenSpan head = tokens_of(blocks.head);
        if (head.end - head.begin >= kMinBlock) {
            plan.head_rule = blocks.head_rule;
            plan.head_tokens = head.end - head.begin;
            for (const auto & piece : pieces(head, head_cap)) plan.extra.push_back(piece);
        }
    }
    if (blocks.tail.end > blocks.tail.begin) {
        const PFlashTokenSpan tail = tokens_of(blocks.tail);
        if (tail.end - tail.begin >= kMinBlock) {
            plan.tail_tokens = tail.end - tail.begin;
            const auto parts = pieces(tail, tail_cap);
            plan.tail = parts.back();
            if (parts.size() > 1) plan.extra.push_back(parts.front());
        }
    }
    return plan;
}

PFlashTokenSpan pflash_decoded_text_span(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt,
        int begin,
        int end,
        const std::string & needle) {
    if (needle.empty() || begin < 0 || end <= begin ||
        end > (int) prompt.size()) {
        return {-1, -1};
    }
    std::string decoded;
    std::vector<size_t> offsets;
    offsets.reserve((size_t)(end - begin));
    for (int index = begin; index < end; ++index) {
        offsets.push_back(decoded.size());
        decoded += tokenizer.token_text(prompt[(size_t) index]);
    }
    const size_t pos = decoded.rfind(needle);
    if (pos == std::string::npos) {
        return {-1, -1};
    }
    const size_t needle_end = pos + needle.size();
    int first = begin;
    while (first + 1 < end && offsets[(size_t)(first + 1 - begin)] <= pos) {
        ++first;
    }
    int after = first;
    while (after < end && offsets[(size_t)(after - begin)] < needle_end) {
        ++after;
    }
    return {first, after};
}

int pflash_query_search_end_from_sentinel(
        const std::vector<int32_t> & original,
        const std::vector<int32_t> & sentinel) noexcept {
    size_t common_suffix = 0;
    while (common_suffix < original.size() &&
           common_suffix < sentinel.size() &&
           original[original.size() - common_suffix - 1] ==
               sentinel[sentinel.size() - common_suffix - 1]) {
        ++common_suffix;
    }
    if (common_suffix == 0 || common_suffix >= original.size()) {
        return -1;
    }
    return static_cast<int>(original.size() - common_suffix);
}
int pflash_query_search_begin_from_sentinel(
        const std::vector<int32_t> & original,
        const std::vector<int32_t> & sentinel) noexcept {
    size_t common_prefix = 0;
    while (common_prefix < original.size() &&
           common_prefix < sentinel.size() &&
           original[common_prefix] == sentinel[common_prefix]) {
        ++common_prefix;
    }
    if (common_prefix >= original.size()) return -1;
    return static_cast<int>(common_prefix);
}

PflashInstructionMessagePlan plan_pflash_instruction_messages(
        const std::vector<ChatMessage> & messages) {
    PflashInstructionMessagePlan plan;
    for (size_t index = 0; index < messages.size(); ++index) {
        const auto & message = messages[index];
        const bool instruction_role =
            message.role == "system" || message.role == "developer";
        if (instruction_role && !message.content.empty()) {
            plan.instruction_messages.push_back(index);
        }
    }
    return plan;
}

PFlashTokenSpan pflash_changed_token_span(
        const std::vector<int32_t> & original,
        const std::vector<int32_t> & variant) noexcept {
    size_t common_prefix = 0;
    while (common_prefix < original.size() &&
           common_prefix < variant.size() &&
           original[common_prefix] == variant[common_prefix]) {
        ++common_prefix;
    }

    size_t common_suffix = 0;
    while (common_suffix < original.size() - common_prefix &&
           common_suffix < variant.size() - common_prefix &&
           original[original.size() - common_suffix - 1] ==
               variant[variant.size() - common_suffix - 1]) {
        ++common_suffix;
    }

    const int begin = static_cast<int>(common_prefix);
    const int end = static_cast<int>(original.size() - common_suffix);
    return end > begin ? PFlashTokenSpan{begin, end}
                       : PFlashTokenSpan{-1, -1};
}

namespace {

// Decoded prompt text plus the character offset each token starts at.
// Tokenizer::decode concatenates per-token text, so the offsets are exact.
struct DecodedPrompt {
    std::string text;
    std::vector<size_t> token_begin;   // size == prompt.size()
};

DecodedPrompt decode_prompt_with_offsets(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt) {
    DecodedPrompt out;
    out.token_begin.reserve(prompt.size());
    std::vector<int32_t> one(1, 0);
    for (int32_t id : prompt) {
        out.token_begin.push_back(out.text.size());
        one[0] = id;
        out.text += tokenizer.decode(one);
    }
    return out;
}

// The token containing character offset `at`, clamped into the prompt.
int token_at_offset(const DecodedPrompt & decoded, size_t at) {
    const auto upper = std::upper_bound(
        decoded.token_begin.begin(), decoded.token_begin.end(), at);
    if (upper == decoded.token_begin.begin()) return 0;
    return (int) (upper - decoded.token_begin.begin() - 1);
}

} // namespace

std::vector<PFlashTokenSpan> canonicalize_pflash_token_spans(
        std::vector<PFlashTokenSpan> spans) {
    std::sort(spans.begin(), spans.end(), [] (
            const PFlashTokenSpan & left,
            const PFlashTokenSpan & right) {
        return left.begin < right.begin ||
            (left.begin == right.begin && left.end < right.end);
    });
    std::vector<PFlashTokenSpan> result;
    for (const PFlashTokenSpan & span : spans) {
        if (!result.empty() && span.begin <= result.back().end) {
            result.back().end = std::max(result.back().end, span.end);
        } else {
            result.push_back(span);
        }
    }
    return result;
}

json pflash_view_pieces_json(const std::vector<PflashViewPiece> & pieces) {
    json out = json::array();
    for (const auto & piece : pieces) {
        if (piece.recall) {
            out.push_back(json::array({piece.begin, piece.end, "recall", piece.block}));
        } else {
            out.push_back(json::array({piece.begin, piece.end, "raw"}));
        }
    }
    return out;
}

std::string pflash_token_fingerprint(
        const std::vector<int32_t> & ids) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (int32_t token : ids) {
        const uint32_t value = static_cast<uint32_t>(token);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<uint8_t>(value >> shift);
            hash *= UINT64_C(1099511628211);
        }
    }

    char encoded[17];
    std::snprintf(encoded, sizeof(encoded), "%016llx",
                  static_cast<unsigned long long>(hash));
    return encoded;
}

PflashChatTurnSpan pflash_chat_query_turn(
        const Tokenizer & marker_tokenizer,
        const ChatMarkers & markers,
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt) {
    PflashChatTurnSpan chosen;
    if (prompt.empty()) return chosen;

    // Marker strings, searched in the decoded prompt text so a drafter whose
    // vocabulary spells the control tokens differently still maps.
    struct Mark {
        size_t at = 0;
        size_t len = 0;
        bool role = false;
        std::string text;
    };
    const auto seq_text = [&marker_tokenizer](
            const std::vector<int32_t> & seq) {
        std::string text;
        for (const int32_t id : seq) text += marker_tokenizer.token_text(id);
        return text;
    };
    std::vector<std::pair<std::string, bool>> needles;
    for (const auto & seq : markers.next_role_starts) {
        std::string text = seq_text(seq);
        if (!text.empty()) needles.emplace_back(std::move(text), true);
    }
    for (const auto & seq : markers.end_msg_seqs) {
        std::string text = seq_text(seq);
        if (!text.empty()) needles.emplace_back(std::move(text), false);
    }
    if (needles.empty()) return chosen;

    const DecodedPrompt decoded =
        decode_prompt_with_offsets(tokenizer, prompt);
    const std::string & text = decoded.text;
    std::vector<Mark> marks;
    for (const auto & [needle, role] : needles) {
        for (size_t at = text.find(needle); at != std::string::npos;
             at = text.find(needle, at + needle.size())) {
            marks.push_back({at, needle.size(), role, needle});
        }
    }
    if (marks.empty()) return chosen;
    std::sort(marks.begin(), marks.end(),
              [] (const Mark & a, const Mark & b) { return a.at < b.at; });

    // Families whose markers name the role (DeepSeek "<｜User｜>", Laguna
    // "<user>") start content at the marker; generic markers (Qwen
    // "<|im_start|>", Gemma "<|turn>") are followed by a "name\n" line.
    const bool marker_carries_role =
        markers.role_starts_delimit || markers.family == "laguna";
    const auto role_from_marker = [] (const std::string & marker) {
        std::string role;
        for (const char c : marker) {
            if (std::isalpha((unsigned char) c)) {
                role += (char) std::tolower((unsigned char) c);
            }
        }
        return role;
    };
    const auto is_space = [] (char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    const auto starts_with = [&text] (size_t at, const char * prefix) {
        return text.compare(at, std::strlen(prefix), prefix) == 0;
    };

    struct Turn {
        size_t role_at = 0;
        size_t content_at = 0;
        size_t content_end = 0;
        size_t close_end = 0;   // past the closing marker, if any
        std::string role;
        bool closed = false;
    };
    std::vector<Turn> turns;
    for (size_t index = 0; index < marks.size(); ++index) {
        const Mark & mark = marks[index];
        if (!mark.role) continue;
        Turn turn;
        turn.role_at = mark.at;
        size_t content_at = mark.at + mark.len;
        if (marker_carries_role) {
            turn.role = role_from_marker(mark.text);
        } else {
            size_t name_end = content_at;
            while (name_end < text.size() && name_end - content_at < 16 &&
                   std::isalpha((unsigned char) text[name_end])) {
                ++name_end;
            }
            turn.role = text.substr(content_at, name_end - content_at);
            if (name_end < text.size() && text[name_end] == '\n') {
                content_at = name_end + 1;
            }
        }
        // A turn ends at its end marker, or -- when role markers delimit
        // (DeepSeek user turns) -- at the next role marker. Nothing after
        // it leaves the turn open to the prompt end.
        size_t content_end = text.size();
        turn.close_end = text.size();
        if (index + 1 < marks.size()) {
            const Mark & next = marks[index + 1];
            content_end = next.at;
            turn.closed = !next.role || markers.role_starts_delimit;
            turn.close_end = next.role ? next.at : next.at + next.len;
        }
        // Content ignores the whitespace the template wraps it in.
        while (content_at < content_end && is_space(text[content_at])) {
            ++content_at;
        }
        while (content_end > content_at && is_space(text[content_end - 1])) {
            --content_end;
        }
        turn.content_at = content_at;
        turn.content_end = content_end;
        // Tool output travels in user turns on some templates.
        if (starts_with(content_at, "<tool_response>") ||
            starts_with(content_at, "<tool_result>")) {
            turn.role = "tool";
        }
        turns.push_back(std::move(turn));
    }
    if (turns.empty()) return chosen;

    // An assistant turn left open at the prompt end is the generation prompt
    // ("<|im_start|>assistant\n<think>\n"): template machinery, never query.
    size_t usable = turns.size();
    const Turn & last = turns.back();
    if (!last.closed && (last.role == "assistant" || last.role == "model")) {
        --usable;
    }
    // The query comes from the latest user turn; a conversation without one
    // falls back to its latest turn with content.
    size_t query_index = turns.size();
    for (size_t index = usable; index-- > 0;) {
        const Turn & turn = turns[index];
        if (turn.content_end <= turn.content_at) continue;
        if (turn.role == "user") { query_index = index; break; }
        if (query_index == turns.size()) query_index = index;
    }
    if (query_index == turns.size()) return chosen;
    const Turn * query = &turns[query_index];

    // Content bounds in tokens: the first token starting at-or-after each
    // character offset, so a token merged across a boundary stays with the
    // content it ends.
    const auto token_from = [&decoded] (size_t at) {
        return (int) (std::lower_bound(
            decoded.token_begin.begin(), decoded.token_begin.end(), at) -
            decoded.token_begin.begin());
    };
    chosen.role_begin = token_at_offset(decoded, query->role_at);
    chosen.content_begin = token_from(query->content_at);
    chosen.content_end = token_from(query->content_end);
    chosen.turn_end = token_from(query->close_end);
    chosen.generation_begin = usable < turns.size()
        ? token_at_offset(decoded, turns.back().role_at)
        : (int) prompt.size();
    chosen.later_turns = query_index + 1 < usable;
    if (chosen.role_begin > chosen.content_begin) {
        chosen.role_begin = chosen.content_begin;
    }
    for (size_t index = 0; index < usable; ++index) {
        const Turn & turn = turns[index];
        PflashChatTurn out;
        out.role_begin = token_at_offset(decoded, turn.role_at);
        out.content_begin = token_from(turn.content_at);
        out.content_end = token_from(turn.content_end);
        out.turn_end = token_from(turn.close_end);
        out.role_begin = (std::min)(out.role_begin, out.content_begin);
        out.role = turn.role;
        chosen.turns.push_back(std::move(out));
    }
    chosen.query_turn = (int) query_index;
    return chosen;
}

bool pflash_content_char_spans(
        const std::string & placeholder_render,
        const std::vector<std::string> & placeholders,
        const std::vector<std::string> & contents,
        const std::string & prompt_text,
        std::vector<std::pair<size_t, size_t>> & spans,
        std::string & error) {
    spans.assign(placeholders.size(), {0, 0});
    if (contents.size() != placeholders.size()) {
        error = "placeholder and content counts differ";
        return false;
    }
    std::string rebuilt;
    rebuilt.reserve(prompt_text.size());
    size_t cursor = 0;
    for (size_t i = 0; i < placeholders.size(); ++i) {
        const std::string & ph = placeholders[i];
        if (ph.empty()) continue;
        const size_t at = placeholder_render.find(ph, cursor);
        if (at == std::string::npos ||
            placeholder_render.find(ph, at + ph.size()) != std::string::npos) {
            error = "message " + std::to_string(i) + " is not rendered exactly once, in order";
            return false;
        }
        rebuilt.append(placeholder_render, cursor, at - cursor);
        spans[i] = {rebuilt.size(), rebuilt.size() + contents[i].size()};
        rebuilt += contents[i];
        cursor = at + ph.size();
    }
    rebuilt.append(placeholder_render, cursor, std::string::npos);
    if (rebuilt != prompt_text) {
        error = "the template does not render message contents verbatim";
        spans.assign(placeholders.size(), {0, 0});
        return false;
    }
    return true;
}

PFlashTokenSpan pflash_char_span_tokens(
        const std::vector<size_t> & token_begin, size_t text_size, size_t begin, size_t end) {
    if (end <= begin || begin >= text_size || token_begin.empty()) return {0, 0};
    // First token whose extent reaches past ``begin`` (the one containing it), and the first token starting at or
    // after ``end``.
    const auto upper = std::upper_bound(token_begin.begin(), token_begin.end(), begin);
    const int first = upper == token_begin.begin() ? 0 : (int) (upper - token_begin.begin() - 1);
    const int last = (int) (std::lower_bound(token_begin.begin(), token_begin.end(), end) - token_begin.begin());
    return last > first ? PFlashTokenSpan{first, last} : PFlashTokenSpan{0, 0};
}

bool pflash_human_message_spans(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & prompt,
        const std::vector<PflashChatTurn> & turns,
        const std::vector<ChatMessage> & messages,
        size_t count,
        std::vector<PFlashTokenSpan> & out) {
    out.clear();
    const auto trim = [] (const std::string & text) {
        const char * space = " \t\n\r";
        const size_t begin = text.find_first_not_of(space);
        if (begin == std::string::npos) return std::string();
        return text.substr(begin, text.find_last_not_of(space) - begin + 1);
    };
    std::vector<size_t> human;
    std::vector<std::string> human_text;
    for (size_t index = 0; index < messages.size(); ++index) {
        if (messages[index].role != "user") continue;
        human.push_back(index);
        human_text.push_back(trim(messages[index].content));
    }
    const DecodedPrompt decoded = decode_prompt_with_offsets(tokenizer, prompt);
    const auto char_at = [&](int token) {
        return token < (int) prompt.size() ? decoded.token_begin[(size_t) token] : decoded.text.size();
    };
    std::vector<std::string> turn_text(turns.size());
    std::vector<uint8_t> turn_usable(turns.size(), 0);
    for (size_t index = 0; index < turns.size(); ++index) {
        const auto & turn = turns[index];
        if (turn.role == "assistant" || turn.role == "model" ||
            turn.role == "system" || turn.role == "developer" ||
            turn.content_begin < 0 || turn.content_end < turn.content_begin ||
            turn.content_end > (int) prompt.size()) {
            continue;
        }
        turn_usable[index] = 1;
        turn_text[index] = trim(tokenizer.decode(std::vector<int32_t>(
            prompt.begin() + turn.content_begin, prompt.begin() + turn.content_end)));
    }
    const size_t wanted = (std::min)(count, human.size());
    for (size_t k = 0; k < wanted; ++k) {
        const size_t h = human.size() - 1 - k;
        const std::string & content = human_text[h];
        if (content.empty()) {
            out.push_back({0, 0});
            continue;
        }
        size_t same = 0;
        size_t rank_from_end = 0;
        for (size_t j = 0; j < human.size(); ++j) {
            if (human_text[j] != content) continue;
            ++same;
            if (j > h) ++rank_from_end;
        }
        std::vector<size_t> matches;
        for (size_t index = 0; index < turns.size(); ++index) {
            if (turn_usable[index] && turn_text[index] == content) matches.push_back(index);
        }
        if (matches.size() != same) {
            out.clear();
            return false;
        }
        const auto & turn = turns[matches[matches.size() - 1 - rank_from_end]];
        // The span of the message's exact content, its own leading and
        // trailing whitespace included (the turn bounds trim whatever
        // whitespace surrounds it): every token overlapping those characters.
        const std::string & raw = messages[human[h]].content;
        const size_t lead = raw.find_first_not_of(" \t\n\r");
        const size_t seg_begin = char_at(turn.content_begin);
        const size_t seg_end = char_at(turn.content_end);
        const std::string seg = decoded.text.substr(seg_begin, seg_end - seg_begin);
        const size_t seg_lead = seg.find_first_not_of(" \t\n\r");
        if (seg_lead == std::string::npos || seg_begin + seg_lead < lead) {
            out.clear();
            return false;
        }
        const size_t char_begin = seg_begin + seg_lead - lead;
        const size_t char_end = char_begin + raw.size();
        if (char_end > decoded.text.size() ||
            decoded.text.compare(char_begin, raw.size(), raw) != 0) {
            out.clear();
            return false;
        }
        const int begin = token_at_offset(decoded, char_begin);
        const int end = (int) (std::lower_bound(decoded.token_begin.begin(),
            decoded.token_begin.end(), char_end) - decoded.token_begin.begin());
        out.push_back({begin, end});
    }
    return true;
}

int pflash_chat_skeleton_tokens() noexcept {
    const char * raw = std::getenv("PFLASH_CHAT_SKELETON_TOKENS");
    if (!raw || !*raw) return 256;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 0) return 256;
    return (int) (std::min)(value, 1L << 20);
}

bool pflash_paragraph_join() noexcept {
    const char * raw = std::getenv("PFLASH_SELECT_PARAGRAPH_JOIN");
    return !(raw && std::string(raw) == "0");
}

std::string pflash_join_kept_spans(
        const Tokenizer & tokenizer,
        const std::vector<int32_t> & ids,
        const std::vector<PFlashTokenSpan> & spans) {
    std::string out;
    int previous_end = -1;
    for (const auto & span : spans) {
        if (span.begin < 0 || span.end > (int) ids.size() || span.end <= span.begin) {
            continue;
        }
        std::string piece = tokenizer.decode(std::vector<int32_t>(
            ids.begin() + span.begin, ids.begin() + span.end));
        if (previous_end >= 0 && span.begin > previous_end && !out.empty() &&
            !piece.empty()) {
            const bool left_break = out.back() == '\n';
            const bool right_break = piece.front() == '\n';
            if (!left_break && !right_break) {
                out += "\n\n";
            } else if (left_break != right_break &&
                       !(out.size() >= 2 && out[out.size() - 2] == '\n') &&
                       !(piece.size() >= 2 && piece[1] == '\n')) {
                out += "\n";
            }
        }
        out += piece;
        previous_end = span.end;
    }
    return out;
}

bool pflash_chat_recall() noexcept {
    const char * raw = std::getenv("PFLASH_CHAT_RECALL");
    return !(raw && std::string(raw) == "0");
}

int pflash_chat_compress_new_tokens() noexcept {
    const char * raw = std::getenv("PFLASH_CHAT_COMPRESS_NEW_TOKENS");
    if (!raw || !*raw) return 16384;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 1) return 16384;
    return (int) (std::min)(value, 1L << 30);
}

int pflash_chat_history_queries() noexcept {
    const char * raw = std::getenv("PFLASH_CHAT_HISTORY_QUERIES");
    if (!raw || !*raw) return 3;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 0) return 3;
    return (int) (std::min)(value, 8L);
}

std::vector<PFlashTokenSpan> pflash_subtract_token_spans(
        const std::vector<PFlashTokenSpan> & spans,
        const std::vector<PFlashTokenSpan> & minus) {
    std::vector<PFlashTokenSpan> out;
    size_t cut = 0;
    for (const auto & span : spans) {
        int begin = span.begin;
        while (cut < minus.size() && minus[cut].end <= begin) ++cut;
        for (size_t index = cut;
             index < minus.size() && minus[index].begin < span.end; ++index) {
            if (minus[index].begin > begin) {
                out.push_back({begin, minus[index].begin});
            }
            begin = (std::max)(begin, minus[index].end);
        }
        if (begin < span.end) out.push_back({begin, span.end});
    }
    return out;
}

std::string pflash_recall_excerpt(
        const std::string & text,
        const std::vector<std::string> & role_markers,
        const std::vector<std::string> & end_markers,
        bool generic_role_lines) {
    std::string out;
    out.reserve(text.size());
    size_t at = 0;
    while (at < text.size()) {
        bool matched = false;
        for (const auto & marker : role_markers) {
            if (marker.empty() || text.compare(at, marker.size(), marker) != 0) {
                continue;
            }
            at += marker.size();
            if (generic_role_lines) {
                size_t name_end = at;
                while (name_end < text.size() && name_end - at < 16 &&
                       std::isalpha((unsigned char) text[name_end])) {
                    ++name_end;
                }
                if (name_end < text.size() && text[name_end] == '\n') {
                    at = name_end + 1;
                }
            }
            out += '\n';
            matched = true;
            break;
        }
        if (matched) continue;
        for (const auto & marker : end_markers) {
            if (marker.empty() || text.compare(at, marker.size(), marker) != 0) {
                continue;
            }
            at += marker.size();
            out += '\n';
            matched = true;
            break;
        }
        if (matched) continue;
        out += text[at++];
    }
    const size_t first = out.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const size_t last = out.find_last_not_of(" \t\r\n");
    return out.substr(first, last - first + 1);
}

bool PflashChatViewStore::find(
        const std::vector<int32_t> & raw_tokens,
        const std::vector<int32_t> & drafter_ids,
        PflashChatView & out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const PflashChatView * best = nullptr;
    for (const auto & view : views_) {
        if (view.raw_gen_begin <= 0 || view.drafter_gen_begin <= 0 ||
            (size_t) view.raw_gen_begin > raw_tokens.size() ||
            (size_t) view.drafter_gen_begin > drafter_ids.size()) {
            continue;
        }
        if (!std::equal(view.raw_tokens.begin(),
                        view.raw_tokens.begin() + view.raw_gen_begin,
                        raw_tokens.begin()) ||
            !std::equal(view.drafter_ids.begin(),
                        view.drafter_ids.begin() + view.drafter_gen_begin,
                        drafter_ids.begin())) {
            continue;
        }
        if (!best || view.raw_gen_begin > best->raw_gen_begin) best = &view;
    }
    if (!best) return false;
    out = *best;
    return true;
}

void PflashChatViewStore::remember(PflashChatView view) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Drop the views this one continues: same conversation, older turn.
    views_.erase(std::remove_if(views_.begin(), views_.end(),
        [&view] (const PflashChatView & old) {
            return old.raw_gen_begin > 0 &&
                old.raw_gen_begin <= view.raw_gen_begin &&
                (size_t) old.raw_gen_begin <= view.raw_tokens.size() &&
                std::equal(old.raw_tokens.begin(),
                           old.raw_tokens.begin() + old.raw_gen_begin,
                           view.raw_tokens.begin());
        }), views_.end());
    views_.push_back(std::move(view));
    while (views_.size() > capacity_) views_.erase(views_.begin());
}

size_t PflashChatViewStore::forget(const std::vector<int32_t> & raw_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t before = views_.size();
    views_.erase(std::remove_if(views_.begin(), views_.end(),
        [&] (const PflashChatView & view) {
            return view.raw_gen_begin > 0 &&
                (size_t) view.raw_gen_begin <= raw_tokens.size() &&
                std::equal(view.raw_tokens.begin(),
                           view.raw_tokens.begin() + view.raw_gen_begin,
                           raw_tokens.begin());
        }), views_.end());
    return before - views_.size();
}

size_t PflashChatViewStore::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return views_.size();
}

bool pflash_full_cache_restore_allowed(
        bool selection_environment_present) noexcept {
    return !selection_environment_present;
}

int pflash_kept_tokens(
        int input_tokens,
        int chunk_size,
        int query_begin,
        int query_end,
        const std::vector<PFlashTokenSpan> & kept_spans,
        bool query_suffix_structural) noexcept {
    if (input_tokens <= 0 || chunk_size <= 0) return 0;
    int kept = 0;
    for (int begin = 0; begin < input_tokens; begin += chunk_size) {
        const int end = (std::min)(input_tokens, begin + chunk_size);
        if (luce::pflash::pflash_chunk_is_structurally_required(
                begin, end, query_begin, query_end, input_tokens,
                kept_spans, query_suffix_structural)) {
            kept += end - begin;
        }
    }
    return kept;
}

double pflash_effective_keep_ratio(
        int input_tokens, int kept_tokens, double keep_ratio) noexcept {
    if (input_tokens <= 0 || !std::isfinite(keep_ratio) || keep_ratio <= 0.0) {
        return keep_ratio;
    }
    const int kept = (std::max)(0, (std::min)(kept_tokens, input_tokens));
    // One token of slack so flooring the budget never lands below `kept`.
    const double budget =
        (double) kept + keep_ratio * (double) (input_tokens - kept) + 1.0;
    return (std::min)(1.0, budget / (double) input_tokens);
}

const char * pflash_admission_name(PflashAdmission admission) noexcept {
    switch (admission) {
    case PflashAdmission::Compress:       return "compress";
    case PflashAdmission::UnderThreshold: return "under_threshold";
    case PflashAdmission::WarmCache:      return "warm_cache";
    case PflashAdmission::NewContent:     return "new_content";
    case PflashAdmission::KeepHistory:    return "keep_history";
    }
    return "compress";
}

bool pflash_cache_admission_enabled() noexcept {
    const char * raw = std::getenv("PFLASH_ADMISSION");
    return raw && std::string(raw) == "cache";
}

PflashAdmission pflash_cache_admission(
        int uncached_droppable, int cached_droppable, int threshold,
        bool raw_fits) noexcept {
    if (!raw_fits) return PflashAdmission::Compress;
    if (uncached_droppable < threshold) return PflashAdmission::UnderThreshold;
    if (cached_droppable >= threshold) return PflashAdmission::WarmCache;
    return PflashAdmission::Compress;
}

bool pflash_has_tool_activity(const json & tools,
                              const std::vector<ChatMessage> & messages) noexcept {
    if ((tools.is_array() || tools.is_object()) && !tools.empty()) return true;
    for (const auto & message : messages) {
        if (message.role == "tool" || message.role == "function") return true;
        if (!message.tool_calls.empty()) return true;
    }
    return false;
}

bool pflash_agent_paste_enabled() noexcept {
    const char * raw = std::getenv("PFLASH_AGENT_PASTE");
    return raw && std::string(raw) == "1";
}

const char * pflash_keep_history_scope(
        const std::vector<PflashChatTurn> & turns, int & newest) noexcept {
    newest = -1;
    if (turns.empty()) return "no_turns";
    const auto & last = turns.back();
    if (last.role != "user" || last.content_begin < 0 ||
        last.content_end <= last.content_begin) {
        return "newest_not_user";
    }
    // A first turn too: whatever precedes the newest user message (the
    // system prompt and tools, earlier turns) is served as it is.
    newest = (int) turns.size() - 1;
    return nullptr;
}

PflashAdmission pflash_keep_history_admission(
        PflashAdmission admission, int new_droppable, int threshold,
        bool arrive) noexcept {
    if (admission == PflashAdmission::UnderThreshold) return admission;
    if (new_droppable >= threshold &&
        (admission == PflashAdmission::Compress ||
         admission == PflashAdmission::WarmCache)) {
        return PflashAdmission::NewContent;
    }
    if (admission == PflashAdmission::Compress ||
        (admission == PflashAdmission::WarmCache && arrive)) {
        return PflashAdmission::KeepHistory;
    }
    return admission;
}

int pflash_raw_base_target(
        const Tokenizer & target, const ChatMarkers & markers,
        const std::vector<int32_t> & prompt, const Tokenizer & drafter,
        const std::vector<int32_t> & drafter_ids,
        const std::vector<PflashChatTurn> & turns, int turn) {
    if (turn < 0 || (size_t) turn >= turns.size()) return -1;
    const int drafter_cut = turns[(size_t) turn].role_begin;
    if (drafter_cut <= 0 || drafter_cut > (int) drafter_ids.size()) return -1;
    const auto parsed = pflash_chat_query_turn(target, markers, target, prompt);
    if (parsed.turns.size() != turns.size() ||
        parsed.turns[(size_t) turn].role != turns[(size_t) turn].role) {
        return -1;
    }
    const int cut = parsed.turns[(size_t) turn].role_begin;
    if (cut <= 0 || cut > (int) prompt.size()) return -1;
    const std::string target_text = target.decode(
        std::vector<int32_t>(prompt.begin(), prompt.begin() + cut));
    const std::string drafter_text = drafter.decode(
        std::vector<int32_t>(drafter_ids.begin(), drafter_ids.begin() + drafter_cut));
    return target_text == drafter_text ? cut : -1;
}

PflashRestorablePrefix pflash_restorable_prefix(
        int ram_tokens, bool disk_enabled, int disk_tokens) noexcept {
    const int ram = (std::max)(0, ram_tokens);
    const int disk = disk_enabled ? (std::max)(0, disk_tokens) : 0;
    if (disk > ram) return {disk, "disk"};
    return {ram, ram > 0 ? "ram" : "none"};
}

int pflash_span_tokens_within(
        const std::vector<PFlashTokenSpan> & spans, int begin, int end) noexcept {
    int tokens = 0;
    for (const auto & span : spans) {
        const int lo = (std::max)(span.begin, begin);
        const int hi = (std::min)(span.end, end);
        if (hi > lo) tokens += hi - lo;
    }
    return tokens;
}

namespace {
int pflash_env_tokens(const char * name, int fallback) noexcept {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || value < 0) return fallback;
    return (int) (std::min)(value, 1L << 30);
}
}  // namespace

int pflash_chat_rebuild_min_tokens() noexcept {
    return pflash_env_tokens("PFLASH_CHAT_REBUILD_MIN_TOKENS", 0);
}

double pflash_chat_rebuild_ratio() noexcept {
    const char * raw = std::getenv("PFLASH_CHAT_REBUILD_RATIO");
    if (!raw || !*raw) return 2.0;
    char * end = nullptr;
    const double value = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(value) || value < 0.0) return 2.0;
    return value;
}

bool pflash_arrive_enabled() noexcept {
    const char * raw = std::getenv("PFLASH_ARRIVE");
    return raw && std::string(raw) == "1";
}

std::vector<PFlashTokenSpan> pflash_complement_token_spans(
        const std::vector<PFlashTokenSpan> & spans, int n) {
    std::vector<PFlashTokenSpan> out;
    int at = 0;
    for (const auto & span : spans) {
        const int begin = (std::max)(0, (std::min)(span.begin, n));
        const int end = (std::max)(0, (std::min)(span.end, n));
        if (begin > at) out.push_back({at, begin});
        at = (std::max)(at, end);
    }
    if (at < n) out.push_back({at, n});
    return out;
}

float pflash_ceiling_retry_keep_ratio(float requested_keep_ratio, int target_ceiling, int overflow,
                                      int & tightening) {
    tightening += overflow + 1;
    const int tightened = target_ceiling - tightening;
    if (tightened <= 0) return 0.0f;
    return requested_keep_ratio * (float) tightened / (float) std::max(1, target_ceiling);
}

int pflash_target_token_ceiling(
        int original_target_tokens, double keep_ratio) noexcept {
    if (original_target_tokens < 0 || !std::isfinite(keep_ratio) ||
        keep_ratio <= 0.0) {
        return -1;
    }
    const double ceiling = std::floor(
        static_cast<double>(original_target_tokens) * keep_ratio);
    if (!std::isfinite(ceiling) || ceiling < 0.0 || ceiling > INT_MAX) {
        return -1;
    }
    return static_cast<int>(ceiling);
}

bool pflash_fail_closed_from_env() noexcept {
    const char * value = std::getenv("PFLASH_FAIL_CLOSED");
    return value != nullptr && *value && std::strcmp(value, "0") != 0;
}

bool pflash_selection_gives_lifts(const luce::pflash::PFlashSelectionConfig & selection) noexcept {
    const char * legacy = std::getenv("PFLASH_QWEN35_LEGACY_SCORER");
    return selection.scorer == luce::pflash::PFlashScorer::Head &&
           selection.strategy == luce::pflash::PFlashSelectStrategy::Segments &&
           !(legacy && std::strcmp(legacy, "1") == 0);
}

std::string pflash_failure_reason(const std::string & error,
                                  const std::string & detail) {
    const auto has = [](const std::string & text, const char * needle) {
        return text.find(needle) != std::string::npos;
    };
    if (has(error, "PFlash relevance spread fallback")) return "spread";
    if (has(error, "PFlash relevance spread unavailable")) return "spread_unavailable";
    if (has(detail, "non-finite") || has(error, "non-finite")) return "nonfinite_scores";
    if (has(error, "remote PFlash drafter")) return "remote_drafter";
    if (has(error, "PFlash compression failed")) return "compress_failed";
    if (has(error, "target-token ceiling")) return "ceiling_exceeded";
    if (has(error, "mapping failed") || has(error, "boundary") ||
        has(error, "normalization failed")) return "mapping_failed";
    if (has(error, "PFlash strict selection") || has(error, "PFlash query head") ||
        has(error, "PFlash region plan")) return "selection_failed";
    return "other";
}

bool pflash_spread_fires(double threshold, bool spread_valid, double spread) noexcept {
    return threshold > 0.0 && spread_valid && std::isfinite(spread) && spread >= threshold;
}

PflashSpreadDecision pflash_spread_decision(double threshold, bool spread_valid,
                                            double spread, bool region_plan) noexcept {
    PflashSpreadDecision decision;
    if (region_plan) {
        decision.skipped = "region_plan";
        return decision;
    }
    decision.fires = pflash_spread_fires(threshold, spread_valid, spread);
    return decision;
}

bool pflash_failure_is_config_error(const std::string & error) {
    // Deterministic for every request of the run (a bad PFLASH_* setting) or
    // a request contract the raw prompt cannot honour: falling back would
    // hide the misconfiguration behind a counter.
    return error.rfind("invalid PFlash strict selection config", 0) == 0 ||
           error.rfind("PFlash pflash_required needs strict budget selection", 0) == 0;
}

PflashFallbackDecision pflash_fallback_decision(
        const std::string & error, bool fail_closed, int raw_prompt_tokens,
        int max_output, int max_ctx) {
    PflashFallbackDecision decision;
    if (fail_closed) {
        decision.refused = "fail_closed";
    } else if (pflash_failure_is_config_error(error)) {
        decision.refused = "config_error";
    } else if (effective_prompt_overflows(raw_prompt_tokens, -1, max_output, max_ctx)) {
        // The admission an uncompressed request gets (validate_request_context /
        // prepare_prompt): the raw prompt plus the reply budget within max_ctx.
        decision.refused = "raw_exceeds_max_ctx";
    } else {
        decision.fallback = true;
    }
    return decision;
}


} // namespace http_detail

namespace {
// Prompt preparation applies exactly one compression policy: FlowKV for
// continuations, a verbatim turn-one anchor, or whole-prompt PFlash.
bool is_continuation_request(const json & messages) {
    if (!messages.is_array()) return false;

    for (const auto & message : messages) {
        if (!message.is_object()) continue;
        if (message.value("role", "") == "assistant") return true;

        if (message.contains("tool_calls")) {
            const auto & tool_calls = message["tool_calls"];
            if (tool_calls.is_array() && !tool_calls.empty()) return true;
        }
        if (message.contains("content") && message["content"].is_array()) {
            for (const auto & block : message["content"]) {
                if (!block.is_object()) continue;
                const std::string type = block.value("type", "");
                if (type == "tool_result" || type == "tool_use") return true;
            }
        }

        const std::string type = message.value("type", "");
        if (type == "function_call" || type == "function_call_output") {
            return true;
        }
    }
    return false;
}

} // namespace

void HttpServer::apply_flowkv_compression(
        const ParsedRequest & req, PreparedPrompt & prepared) {
    int hot_window = 2;
    const char * hot_window_env = std::getenv("PFLASH_FREEZE_HOT_WINDOW");
    if (hot_window_env && *hot_window_env) {
        const int configured_window = std::atoi(hot_window_env);
        if (configured_window > 0) hot_window = configured_window;
    }

    const int message_count = (int) req.messages.size();
    if (message_count < 2 + hot_window) {
        std::fprintf(stderr,
            "[flowkv] too few turns (n_msgs=%d hot_window=%d) — skip\n",
            message_count, hot_window);
        return;
    }

    const int aged_begin = 1;
    const int aged_end = message_count - hot_window;

    struct AgedMessage {
        int index = -1;
        std::vector<int32_t> drafter_ids;
        PrefixHash cache_key{};
    };

    // FlowKV's curve follows the total request length, not the size of each
    // individual message. This makes one configuration adapt consistently as
    // a conversation grows.
    const float keep_ratio = http_detail::resolve_pflash_keep_ratio(
        pflash_keep_ratio(config_, (int) req.prompt_tokens.size()),
        req.session_id, sessions_);

    auto message_text = [](const json & message) {
        std::string content;
        if (!message.is_object() || !message.contains("content")) {
            return content;
        }
        const auto & value = message["content"];
        if (value.is_string()) {
            content = value.get<std::string>();
        } else if (value.is_array()) {
            for (const auto & part : value) {
                if (!part.is_object()) continue;
                const std::string type = part.value("type", "");
                if (type == "text" || type == "input_text" ||
                    type == "output_text") {
                    content += part.value("text", "");
                }
            }
        }
        return content;
    };

    // AUTO is based on the aggregate aged history, matching the total-prompt
    // threshold users configure. Once active, avoid tiny per-message scoring
    // jobs that cost more than they remove.
    int aged_token_estimate = 0;
    std::vector<AgedMessage> aged_messages;
    for (int index = aged_begin; index < aged_end; ++index) {
        const std::string content = message_text(req.messages[index]);
        if (content.empty()) continue;

        auto ids = drafter_tokenizer_->encode(content);
        aged_token_estimate += (int) ids.size();
        if ((int) ids.size() < http_detail::kFlowKvInertMinTokens) continue;

        // The same aged message can be revisited at a different point on the
        // context-length curve. Include the selected ratio in the cache key so
        // a 10% result is not reused when the larger context asks for 2%.
        ids.push_back((int32_t) std::lround(keep_ratio * 1000000.0f));
        const PrefixHash key = frozen_block_key(
            ids.data(), 0, (int) ids.size());
        ids.pop_back();
        aged_messages.push_back({index, std::move(ids), key});
    }

    const int activation_threshold =
        http_detail::flowkv_activation_threshold(config_);
    if (!http_detail::flowkv_should_activate(
            config_, aged_token_estimate)) {
        std::fprintf(stderr,
            "[flowkv] aged band %d toks < activation threshold %d — skip\n",
            aged_token_estimate, activation_threshold);
        return;
    }
    if (aged_messages.empty()) {
        std::fprintf(stderr,
            "[flowkv] no aged messages >= %d tokens — skip\n",
            http_detail::kFlowKvInertMinTokens);
        return;
    }

    json modified_messages = req.messages;
    bool any_compressed = false;
    int cache_hits = 0;
    const auto residency_action = resolve_draft_residency_action(
        config_.draft_residency,
        DraftResidencyContext{
            DraftResidencyUse::PFlashCompress,
            config_.lazy_draft,
            !config_.draft_path.empty(),
        });

    std::vector<ModelBackend::CompressRequest> compress_requests;
    std::vector<int> compress_message_indices;
    std::vector<PrefixHash> compress_cache_keys;
    compress_requests.reserve(aged_messages.size());
    compress_message_indices.reserve(aged_messages.size());
    compress_cache_keys.reserve(aged_messages.size());

    for (auto & aged : aged_messages) {
        auto cache_it = frozen_content_cache_.find(aged.cache_key);
        if (cache_it != frozen_content_cache_.end()) {
            modified_messages[aged.index]["content"] = cache_it->second;
            any_compressed = true;
            ++cache_hits;
            std::fprintf(stderr,
                "[flowkv] msg[%d] cache hit (%zu drafter toks)\n",
                aged.index, aged.drafter_ids.size());
            continue;
        }

        ModelBackend::CompressRequest compress_request;
        compress_request.input_ids = std::move(aged.drafter_ids);
        compress_request.keep_ratio = keep_ratio;
        compress_request.drafter_path = config_.pflash_drafter_path;
        compress_request.drafter_gpu = config_.pflash_drafter_gpu;
        compress_request.skip_park = config_.pflash_skip_park;
        compress_request.residency_action = residency_action;
        compress_requests.push_back(std::move(compress_request));
        compress_message_indices.push_back(aged.index);
        compress_cache_keys.push_back(aged.cache_key);
    }

    std::vector<ModelBackend::CompressResult> compress_results;
    if (!compress_requests.empty()) {
        if (config_.pflash_remote_drafter) {
            compress_results.resize(compress_requests.size());
            if (!pflash_remote_.active() &&
                !pflash_remote_.start(config_.pflash_remote.ipc_bin,
                                      config_.pflash_drafter_path,
                                      config_.pflash_drafter_gpu,
                                      config_.pflash_remote.work_dir)) {
                std::fprintf(stderr,
                    "[flowkv] remote PFlash drafter start failed\n");
            } else {
                for (size_t index = 0; index < compress_requests.size(); ++index) {
                    auto & result = compress_results[index];
                    result.ok = pflash_remote_.compress(
                        compress_requests[index].input_ids,
                        compress_requests[index].keep_ratio,
                        result.compressed_ids);
                }
                if (residency_action == DraftResidencyAction::ReleaseAfterUse) {
                    pflash_remote_.close();
                }
            }
        } else {
            compress_results = backend_.compress_batch(compress_requests);
        }
    }

    for (size_t index = 0; index < compress_requests.size(); ++index) {
        if (index >= compress_results.size() ||
            !compress_results[index].ok ||
            compress_results[index].compressed_ids.empty()) {
            std::fprintf(stderr,
                "[flowkv] msg[%d] compress failed — kept verbatim\n",
                compress_message_indices[index]);
            continue;
        }

        const auto & result = compress_results[index];
        const std::string compressed_text =
            drafter_tokenizer_->decode(result.compressed_ids);
        modified_messages[compress_message_indices[index]]["content"] =
            compressed_text;
        any_compressed = true;
        std::fprintf(stderr,
            "[flowkv] msg[%d] %zu → %zu drafter toks (keep=%.2f)\n",
            compress_message_indices[index],
            compress_requests[index].input_ids.size(),
            result.compressed_ids.size(), compress_requests[index].keep_ratio);

        if (frozen_content_cache_.size() >= kFrozenCacheMax) {
            std::fprintf(stderr,
                "[flowkv] cache full (%zu entries) — clearing\n",
                frozen_content_cache_.size());
            frozen_content_cache_.clear();
        }
        frozen_content_cache_.emplace(
            compress_cache_keys[index], compressed_text);
    }

    if (!any_compressed) {
        std::fprintf(stderr,
            "[flowkv] no aged msgs above threshold — skip\n");
        return;
    }

    const std::vector<ChatMessage> chat_messages = normalize_chat_messages(
        modified_messages, req.format, tool_memory_, config_.chat_template_src.empty());

    std::string rendered;
    std::string render_error;
    if (!render_messages_to_text(
            chat_messages, req, /*add_generation_prompt=*/true,
            rendered, render_error)) {
        std::fprintf(stderr,
            "[flowkv] re-render failed (%s) — skipping\n",
            render_error.c_str());
        return;
    }

    const int tokens_before = (int) prepared.tokens.size();
    prepared.tokens = tokenizer_.encode(rendered);
    prepared.compressed = true;
    prepared.flowkv = true;
    std::fprintf(stderr,
        "[flowkv] %d → %d target toks "
        "(%zu eligible aged msgs, %d cache hits, keep=%.3f, hot_window=%d)\n",
        tokens_before, (int) prepared.tokens.size(),
        aged_messages.size(), cache_hits, keep_ratio, hot_window);
}

std::string HttpServer::apply_pflash_compression(
        const ParsedRequest & req, PreparedPrompt & prepared) {
    const bool selection_environment =
        luce::pflash::has_pflash_selection_environment();
    // Concurrent serving measured the cache on the scheduler thread, which
    // owns the prefix cache, before handing the request over.
    const bool cache_measured = req.pflash_cached_prefix.has_value();
    auto [full_slot, full_len] = cache_measured
        ? std::pair<int, int>{-1, 0}
        : prefix_cache_.lookup_full(req.prompt_tokens);
    if (http_detail::pflash_full_cache_restore_allowed(
            selection_environment) && full_slot >= 0) {
        std::fprintf(stderr,
            "[pflash] full-cache hit slot=%d — skipping compress\n",
            full_slot);
        prepared.compressed = true;
        prepared.full_cache_hit_slot = full_slot;
        prepared.full_cache_hit_len = full_len;
        // The restore path only needs a prompt whose length matches snap_pos.
        prepared.tokens.assign((size_t) full_len, 0);
        prepared.full_cache_served_tokens = full_len;
        return {};
    }

    const int prompt_tokens = (int) req.prompt_tokens.size();
    const std::string prompt_text = tokenizer_.decode(req.prompt_tokens);
    auto drafter_ids = drafter_tokenizer_->encode(prompt_text);

    if (drafter_ids.empty()) {
        return "PFlash drafter tokenizer produced an empty prompt";
    }

    luce::pflash::PFlashSelectionConfig experiment;
    std::string experiment_error;
    if (!luce::pflash::resolve_pflash_selection(
            (int) drafter_ids.size(), 32, experiment, experiment_error)) {
        return "invalid PFlash strict selection config: " + experiment_error;
    }
    if (!experiment.selection_active && !req.pflash_required.empty()) {
        return "PFlash pflash_required needs strict budget selection";
    }
    if (experiment.fallback_spread > 0.0 && config_.pflash_remote_drafter) {
        return "invalid PFlash strict selection config: PFLASH_FALLBACK_SPREAD needs the "
            "in-process drafter";
    }

    const bool messages_input =
        req.messages.is_array() && !req.messages.empty();
    const bool raw_text_input = req.messages.is_string();
    const char * parser_input_kind = messages_input
        ? "messages" : (raw_text_input ? "raw_text" : "unsupported");
    const bool tail_parser = experiment.query_parser ==
        luce::pflash::PFlashQueryParser::ArbitraryTail;
    std::string parser_selection_rule;
    std::string last_user_text;
    int query_content_begin = -1;
    int query_content_end = -1;
    // Complete token span of the scorer query: an explicit pflash_query
    // (benchmark override) mapped against the decoded token text, or the
    // tail of the latest user turn (chat default). The strict selector keeps
    // the whole span mandatory; the scorer window is its tail.
    PFlashTokenSpan query_span{-1, -1};
    std::string query_span_rule;
    // Assistant and tool turns after the query's turn are context the query
    // scores, not a kept suffix (strict selection only).
    bool query_suffix_candidates = false;
    // Earlier user questions of a multi-turn chat, most recent first: they
    // score the context alongside the current query at halving weights.
    std::vector<PFlashTokenSpan> history_query_spans;
    // The window a later request of this chat scores for the latest question
    // as a history query, when this request does not score it (below).
    std::vector<PFlashTokenSpan> keep_query_spans;
    // The latest user turn's tail (PFLASH_SELECT_QUERY_TOKENS), a second
    // query window next to the prompt-end query: literal strings in the
    // question (an identifier, a described function) match their passage.
    PFlashTokenSpan turn_query_span{-1, -1};
    // Header ("<|im_start|>user\n") opening the query's turn, when the chat
    // markers resolved it — pinned mandatory so a compressed prompt keeps
    // the current turn's role envelope.
    PFlashTokenSpan query_role_header{-1, -1};
    std::vector<PFlashTokenSpan> required_instruction_spans;
    // PFLASH_SELECT_QUERY_PROBE=1: the latest human user messages' content
    // spans for the request probe (nothing is computed with the flag off).
    PFlashRequestMessages request_probe_messages;
    // Kept verbatim like the required spans. The system prompt never loses
    // its pin: when it alone does not fit the context the request fails.
    // Developer messages and tool definitions that do not fit are scored
    // like any other context.
    std::vector<PFlashTokenSpan> system_spans;
    std::vector<PFlashTokenSpan> instruction_role_spans;
    // Chat-first scorer query: the latest user turn's content span, located
    // by the rendered prompt's own control markers. Feeds the strict tail
    // parser and the legacy window; unused when a benchmark parser
    // (latest_user) or a marker-less prompt needs the sentinel mapping.
    // PFLASH_SELECT_QUERY_HEAD=1 under the chat parser: the latest human
    // message's content span (the query head's source).
    PFlashTokenSpan human_query_content{-1, -1};
    http_detail::PflashChatTurnSpan chat_turn;
    // PFLASH_UNIFIED=1: the normalised messages the prompt was rendered from (unused otherwise).
    std::vector<ChatMessage> unified_messages;
    if (!experiment.configured || tail_parser) {
        ChatMarkers chat_markers;
        if (resolve_chat_markers(tokenizer_, chat_markers)) {
            chat_turn = http_detail::pflash_chat_query_turn(
                tokenizer_, chat_markers, *drafter_tokenizer_, drafter_ids);
        }
    }
    if (experiment.configured) {
        if (!messages_input && !raw_text_input) {
            return "PFlash strict selection input has no parseable text";
        }
        try {
            auto messages =
                normalize_chat_messages(req.messages, req.format, tool_memory_,
                                        config_.chat_template_src.empty());
            if (messages.empty()) {
                return "PFlash strict selection normalized messages are empty";
            }
            if (pflash_unified_) unified_messages = messages;

            int last_user_index = -1;
            for (int index = (int) messages.size() - 1; index >= 0; --index) {
                if (messages[(size_t) index].role == "user") {
                    last_user_index = index;
                    break;
                }
            }
            if (last_user_index >= 0) {
                last_user_text = messages[(size_t) last_user_index].content;
            }

            const bool semantic_parser = experiment.query_parser ==
                luce::pflash::PFlashQueryParser::SemanticUser;
            // The latest user message bounds the query; the chat parser
            // falls back to the last message when there is none.
            int boundary_index = (int) messages.size() - 1;
            if (!raw_text_input && (semantic_parser || last_user_index >= 0)) {
                boundary_index = last_user_index;
            }

            static constexpr const char * kContentBegin =
                "__LUCE_PFLASH_CONTENT_BEGIN_02C47F91__";
            static constexpr const char * kContentEnd =
                "__LUCE_PFLASH_CONTENT_END_6E6B61A8__";
            const auto map_message_content = [&] (
                    size_t message_index,
                    int & content_begin,
                    int & content_end,
                    std::string & boundary_error) -> bool {
                auto begin_messages = messages;
                begin_messages[message_index].content =
                    std::string(kContentBegin) +
                    begin_messages[message_index].content;
                auto end_messages = messages;
                end_messages[message_index].content += kContentEnd;

                std::string begin_rendered;
                std::string end_rendered;
                if (!render_messages_to_text(
                        begin_messages, req, /*add_generation_prompt=*/true,
                        begin_rendered, boundary_error)) {
                    boundary_error = "content-start render failed: " +
                        boundary_error;
                    return false;
                }
                boundary_error.clear();
                if (!render_messages_to_text(
                        end_messages, req, /*add_generation_prompt=*/true,
                        end_rendered, boundary_error)) {
                    boundary_error = "content-end render failed: " +
                        boundary_error;
                    return false;
                }

                const auto begin_ids = drafter_tokenizer_->encode(
                    tokenizer_.decode(tokenizer_.encode(begin_rendered)));
                const auto end_ids = drafter_tokenizer_->encode(
                    tokenizer_.decode(tokenizer_.encode(end_rendered)));
                content_begin =
                    http_detail::pflash_query_search_begin_from_sentinel(
                        drafter_ids, begin_ids);
                content_end =
                    http_detail::pflash_query_search_end_from_sentinel(
                        drafter_ids, end_ids);
                if (content_begin < 0 || content_end <= content_begin ||
                    content_end >= (int) drafter_ids.size()) {
                    boundary_error = "content boundary mapping failed";
                    return false;
                }
                return true;
            };
            const auto map_rendered_message = [&] (
                    size_t message_index,
                    PFlashTokenSpan & message_span,
                    std::string & boundary_error) -> bool {
                auto without_message = messages;
                without_message.erase(without_message.begin() + message_index);

                std::string without_message_rendered;
                if (!render_messages_to_text(
                        without_message, req, /*add_generation_prompt=*/true,
                        without_message_rendered, boundary_error)) {
                    boundary_error = "message-removal render failed: " +
                        boundary_error;
                    return false;
                }
                const auto without_message_ids = drafter_tokenizer_->encode(
                    tokenizer_.decode(tokenizer_.encode(
                        without_message_rendered)));
                message_span = http_detail::pflash_changed_token_span(
                    drafter_ids, without_message_ids);
                if (message_span.begin < 0) {
                    boundary_error =
                        "complete rendered message did not map to a prompt span";
                    return false;
                }
                return true;
            };

            std::string boundary_error;
            // Chat default: the latest user turn's content bounds come from
            // the rendered prompt's control markers — no sentinel re-renders.
            if (tail_parser && chat_turn.valid()) {
                query_content_begin = chat_turn.content_begin;
                query_content_end = chat_turn.content_end;
                if (chat_turn.role_begin >= 0 &&
                    chat_turn.role_begin < chat_turn.content_begin) {
                    query_role_header = {chat_turn.role_begin,
                                         chat_turn.content_begin};
                }
            }
            if (query_content_begin < 0) {
                // Marker-less prompts (and the benchmark's latest_user
                // parser) still locate the boundary through sentinel
                // renders of the boundary message.
                if (boundary_index < 0 ||
                    (semantic_parser && !raw_text_input &&
                     last_user_text.empty())) {
                    return "PFlash strict selection latest-user boundary is unavailable";
                }
                if (!map_message_content(
                        (size_t) boundary_index,
                        query_content_begin, query_content_end,
                        boundary_error)) {
                    return "PFlash strict selection " + boundary_error;
                }
            }
            if (query_content_begin < 0 ||
                query_content_end <= query_content_begin ||
                query_content_end > (int) drafter_ids.size()) {
                return "PFlash strict selection content boundary mapping failed";
            }
            // Chat default: without an explicit pflash_query the scorer
            // query is the prompt's last token -- where the model starts
            // answering, having read the whole request wherever the question
            // sits in it. Nothing is parsed out of the user's text: the
            // latest turn is scored like the rest of the conversation. A
            // prompt without chat markers falls back to its content's tail.
            if (tail_parser && req.pflash_query.empty()) {
                const int prompt_end = (int) drafter_ids.size();
                if (chat_turn.valid() &&
                    chat_turn.generation_begin > 0 &&
                    chat_turn.generation_begin < prompt_end) {
                    query_span = {prompt_end - 1, prompt_end};
                    query_span_rule = "prompt_end";
                    const auto tail = http_detail::pflash_tail_query_window(
                        drafter_ids, experiment.query_tokens,
                        chat_turn.content_end, chat_turn.content_begin);
                    if (tail.valid()) {
                        turn_query_span = {tail.end - tail.tokens, tail.end};
                    }
                } else {
                    const auto window = http_detail::pflash_tail_query_window(
                        drafter_ids, experiment.query_tokens,
                        query_content_end, query_content_begin);
                    if (window.valid()) {
                        query_span = {window.end - window.tokens, window.end};
                        query_span_rule =
                            raw_text_input ? "content_tail" : "prompt_tail";
                    }
                }
            }
            const bool prompt_end_query = query_span_rule == "prompt_end";

            if (experiment.selection_active) {
                const auto instruction_plan =
                    http_detail::plan_pflash_instruction_messages(messages);
                for (size_t instruction_index :
                        instruction_plan.instruction_messages) {
                    PFlashTokenSpan instruction_span;
                    boundary_error.clear();
                    if (!map_rendered_message(
                            instruction_index, instruction_span,
                            boundary_error)) {
                        return "PFlash strict selection instruction mapping failed: " +
                            boundary_error;
                    }
                    (messages[instruction_index].role == "system"
                        ? system_spans : instruction_role_spans)
                        .push_back(instruction_span);
                }

                if (!req.tools.is_null() && !req.tools.empty()) {
                    ParsedRequest tool_free_req = req;
                    tool_free_req.tools = json::array();
                    std::string tool_free_rendered;
                    boundary_error.clear();
                    if (!render_messages_to_text(
                            messages, tool_free_req,
                            /*add_generation_prompt=*/true,
                            tool_free_rendered, boundary_error)) {
                        return "PFlash strict selection tool mapping failed: " +
                            boundary_error;
                    }
                    const auto tool_free_ids = drafter_tokenizer_->encode(
                        tokenizer_.decode(tokenizer_.encode(tool_free_rendered)));
                    const PFlashTokenSpan tool_span =
                        http_detail::pflash_changed_token_span(
                            drafter_ids, tool_free_ids);
                    if (tool_span.begin < 0) {
                        return "PFlash strict selection tool mapping failed: "
                            "tools did not produce a retained prompt span";
                    }
                    instruction_role_spans.push_back(tool_span);
                }

                // Client-declared literal text that must survive compression
                // (e.g. an answer-format directive embedded in the user
                // message). Each string maps to its last occurrence inside
                // the boundary content; mapping failure fails the request
                // rather than silently keeping a shorter span.
                for (const auto & required : req.pflash_required) {
                    if (required.empty()) continue;
                    const PFlashTokenSpan required_span =
                        http_detail::pflash_decoded_text_span(
                            *drafter_tokenizer_, drafter_ids,
                            query_content_begin, query_content_end, required);
                    if (required_span.begin < 0) {
                        return "PFlash strict selection required-text mapping "
                            "failed: a pflash_required string does not occur "
                            "in the latest user content";
                    }
                    required_instruction_spans.push_back(required_span);
                }
                // An explicit scorer query replaces the chat-derived one and
                // pins its complete span: the whole question is mandatory
                // even though the scorer only consumes its bounded tail.
                // Mapping against the decoded content text (not a standalone
                // encoding) keeps BPE boundary merges like " What" inside the
                // span. Benchmark-only: under the chat tail parser the query
                // may sit anywhere before the user turn's closing marker;
                // latest_user still scopes it to the user message.
                if (!req.pflash_query.empty()) {
                    const int query_search_begin =
                        semantic_parser ? query_content_begin : 0;
                    query_span = http_detail::pflash_decoded_text_span(
                        *drafter_tokenizer_, drafter_ids,
                        query_search_begin, query_content_end,
                        req.pflash_query);
                    query_span_rule = "explicit_query_span";
                    if (query_span.begin < 0) {
                        return semantic_parser
                            ? "PFlash strict selection explicit query mapping "
                              "failed: pflash_query does not occur in the "
                              "latest user content"
                            : "PFlash strict selection explicit query mapping "
                              "failed: pflash_query does not occur in the "
                              "prompt";
                    }
                }
                if (query_span.begin >= 0) {
                    required_instruction_spans.push_back(query_span);
                }
                if (prompt_end_query) {
                    // The whole generation prompt stays verbatim; the query
                    // is its last token.
                    required_instruction_spans.push_back(
                        {chat_turn.generation_begin, (int) drafter_ids.size()});
                }
                if (query_role_header.begin >= 0) {
                    required_instruction_spans.push_back(query_role_header);
                }
                // An agent loop puts assistant and tool turns after the
                // user's: they compete for the budget like the context before
                // the query. What stays is the rest of the query's turn
                // through its closing marker, and the generation prompt.
                if (chat_turn.valid() && chat_turn.later_turns &&
                    query_span.begin >= chat_turn.content_begin &&
                    query_span.end <= chat_turn.content_end) {
                    query_suffix_candidates = true;
                    if (chat_turn.turn_end > query_span.end) {
                        required_instruction_spans.push_back(
                            {query_span.end, chat_turn.turn_end});
                    }
                    if (chat_turn.generation_begin < (int) drafter_ids.size()) {
                        required_instruction_spans.push_back(
                            {chat_turn.generation_begin,
                             (int) drafter_ids.size()});
                    }
                }
                // Multi-turn skeleton: every other turn keeps its role
                // header, and short user turns and assistant answers stay
                // whole -- what the conversation said rather than the
                // material it quoted. Like instructions, they are scored as
                // context when they alone would not fit.
                if (chat_turn.valid()) {
                    const int skeleton_tokens =
                        http_detail::pflash_chat_skeleton_tokens();
                    for (size_t index = 0; index < chat_turn.turns.size();
                         ++index) {
                        // With a prompt-end query the latest user turn is
                        // no longer pinned as the query: it follows the same
                        // rule as every other turn.
                        if ((int) index == chat_turn.query_turn &&
                            !prompt_end_query) {
                            continue;
                        }
                        const auto & turn = chat_turn.turns[index];
                        if (turn.role == "system") continue;
                        if (turn.content_begin > turn.role_begin) {
                            instruction_role_spans.push_back(
                                {turn.role_begin, turn.content_begin});
                        }
                        const bool conversational = turn.role == "user" ||
                            turn.role == "assistant" || turn.role == "model";
                        if (conversational && skeleton_tokens > 0 &&
                            turn.content_end - turn.content_begin <=
                                skeleton_tokens &&
                            turn.turn_end > turn.role_begin) {
                            instruction_role_spans.push_back(
                                {turn.role_begin, turn.turn_end});
                        }
                    }
                    const size_t history_queries =
                        (size_t) http_detail::pflash_chat_history_queries();
                    for (int index = chat_turn.query_turn - 1;
                         index >= 0 &&
                             history_query_spans.size() < history_queries;
                         --index) {
                        const auto & turn = chat_turn.turns[(size_t) index];
                        if (turn.role != "user") continue;
                        if (prompt_end_query) {
                            // The earlier question's counterpart of the
                            // prompt's last token: the last token of the
                            // header of the reply that followed it.
                            const size_t reply = (size_t) index + 1;
                            if (reply < chat_turn.turns.size() &&
                                chat_turn.turns[reply].role != "user" &&
                                chat_turn.turns[reply].content_begin >
                                    chat_turn.turns[reply].role_begin) {
                                const int end = chat_turn.turns[reply].content_begin;
                                history_query_spans.push_back({end - 1, end});
                            }
                            continue;
                        }
                        const auto window = http_detail::pflash_tail_query_window(
                            drafter_ids, experiment.query_tokens,
                            turn.content_end, turn.content_begin);
                        if (window.valid()) {
                            history_query_spans.push_back(
                                {window.end - window.tokens, window.end});
                        }
                    }
                    // A tool session's prompt ends after tool output, so the
                    // latest question's history window (the header of the
                    // reply that followed it) is no query here. The next
                    // question scores it; the drafter keeps its rows so that
                    // request resumes the scoring session instead of
                    // scoring the whole prompt again.
                    const size_t reply = (size_t) chat_turn.query_turn + 1;
                    if (prompt_end_query && history_queries > 0 &&
                        chat_turn.query_turn >= 0 &&
                        reply < chat_turn.turns.size() &&
                        chat_turn.turns[reply].role != "user" &&
                        chat_turn.turns[reply].content_begin >
                            chat_turn.turns[reply].role_begin) {
                        const int end = chat_turn.turns[reply].content_begin;
                        keep_query_spans.push_back({end - 1, end});
                    }
                }
                // The last non-system turns before the generation prompt
                // (latest first), from the rendered prompt's chat markers:
                // request-probe candidates (V2-A3) and the identifier query.
                http_detail::PflashChatTurnSpan marker_turns;
                bool marker_turns_ready = false;
                const auto recent_turns = [&] (int count) {
                    if (!marker_turns_ready) {
                        marker_turns = chat_turn;
                        if (marker_turns.turns.empty()) {
                            ChatMarkers recent_markers;
                            if (resolve_chat_markers(tokenizer_, recent_markers)) {
                                marker_turns = http_detail::pflash_chat_query_turn(
                                    tokenizer_, recent_markers, *drafter_tokenizer_, drafter_ids);
                            }
                        }
                        marker_turns_ready = true;
                    }
                    std::vector<PFlashTokenSpan> regions;
                    for (size_t index = marker_turns.turns.size();
                         index-- > 0 && (int) regions.size() < count;) {
                        const auto & turn = marker_turns.turns[index];
                        if (turn.role == "system") continue;
                        if (marker_turns.generation_begin > 0 &&
                            turn.role_begin >= marker_turns.generation_begin) {
                            continue;
                        }
                        if (turn.content_begin < 0 || turn.content_end <= turn.content_begin ||
                            turn.content_end > (int) drafter_ids.size()) {
                            continue;
                        }
                        regions.push_back({turn.content_begin, turn.content_end});
                    }
                    return regions;
                };
                // The content spans of the latest ``count`` human messages
                // (role "user" after normalisation: tool results are role
                // "tool" from every API format, also when the template renders
                // them inside a user turn), latest first: by the rendered
                // prompt's chat markers, else by sentinel renders.
                std::vector<size_t> mapped_human;   // indices of the last map_human_messages call
                const auto map_human_messages = [&] (
                        size_t count, std::vector<PFlashTokenSpan> & out,
                        std::string & error) -> const char * {
                    std::vector<size_t> human;
                    for (size_t index = messages.size();
                         index-- > 0 && human.size() < count;) {
                        if (messages[index].role == "user") human.push_back(index);
                    }
                    mapped_human = human;
                    recent_turns(0);   // resolves marker_turns
                    if (http_detail::pflash_human_message_spans(
                            *drafter_tokenizer_, drafter_ids, marker_turns.turns, messages,
                            human.size(), out)) {
                        return "markers";
                    }
                    out.clear();
                    for (size_t index : human) {
                        const std::string & content = messages[index].content;
                        if (content.find_first_not_of(" \t\n\r") == std::string::npos) {
                            out.push_back({0, 0});
                            continue;
                        }
                        int begin = -1;
                        int end = -1;
                        std::string mapping_error;
                        if (!map_message_content(index, begin, end, mapping_error)) {
                            out.clear();
                            error = mapping_error;
                            break;
                        }
                        out.push_back({begin, end});
                    }
                    return "sentinel";
                };
                // V2-A3 candidates: the content spans of the last ``count``
                // non-system messages (latest first), found in render order
                // from the generation prompt backwards: each message's content
                // (trimmed) must occur before the previous match.
                const auto map_recent_messages = [&] (
                        int count, std::vector<PFlashTokenSpan> & spans,
                        std::vector<int> & indices, std::string & error) {
                    recent_turns(0);
                    const http_detail::DecodedPrompt decoded =
                        http_detail::decode_prompt_with_offsets(*drafter_tokenizer_, drafter_ids);
                    size_t cursor = decoded.text.size();
                    if (marker_turns.generation_begin > 0 &&
                        marker_turns.generation_begin < (int) drafter_ids.size()) {
                        cursor = decoded.token_begin[(size_t) marker_turns.generation_begin];
                    }
                    for (size_t index = messages.size();
                         index-- > 0 && (int) spans.size() < count;) {
                        if (messages[index].role == "system") continue;
                        const std::string & raw = messages[index].content;
                        const size_t lead = raw.find_first_not_of(" \t\n\r");
                        if (lead == std::string::npos) {
                            spans.push_back({0, 0});
                            indices.push_back((int) index);
                            continue;
                        }
                        const size_t tail = raw.find_last_not_of(" \t\n\r");
                        const std::string content = raw.substr(lead, tail - lead + 1);
                        if (content.size() > cursor) {
                            error = "recent message content does not fit before the next one";
                            spans.clear();
                            indices.clear();
                            return;
                        }
                        const size_t at = decoded.text.rfind(content, cursor - content.size());
                        if (at == std::string::npos) {
                            error = "recent message content not found in render order";
                            spans.clear();
                            indices.clear();
                            return;
                        }
                        const int begin = http_detail::token_at_offset(decoded, at);
                        const int end = (int) (std::lower_bound(
                            decoded.token_begin.begin(), decoded.token_begin.end(),
                            at + content.size()) - decoded.token_begin.begin());
                        spans.push_back({begin, end});
                        indices.push_back((int) index);
                        cursor = at;
                    }
                };
                if (experiment.query_probe) {
                    const char * mapping = map_human_messages(
                        luce::pflash::kRequestMessages, request_probe_messages.human,
                        request_probe_messages.error);
                    for (size_t index : mapped_human) {
                        request_probe_messages.human_index.push_back((int) index);
                    }
                    map_recent_messages(INT_MAX,   // every non-system message (V2-A5)
                                        request_probe_messages.recent,
                                        request_probe_messages.recent_index,
                                        request_probe_messages.recent_error);
                    // cand_v5 / stage 2 (STAGE2-CONTRACT.md section 1): every message's role and the tokens
                    // overlapping its exact content, from one render with a placeholder per content (read only
                    // by a cand_v5 probe; any failure falls the request back to today's windows).
                    {
                        auto & all = request_probe_messages;
                        std::vector<ChatMessage> placeholder_messages = messages;
                        std::vector<std::string> placeholders(messages.size());
                        std::vector<std::string> contents(messages.size());
                        for (size_t index = 0; index < messages.size() && all.all_error.empty(); ++index) {
                            const std::string & role = messages[index].role;
                            if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
                                all.all_error = "unsupported message role " + role;
                                break;
                            }
                            all.all_roles.push_back(role);
                            contents[index] = messages[index].content;
                            if (role == "system") continue;   // never a candidate nor in E
                            placeholders[index] = "\x1e" "PFLASH-MESSAGE-" + std::to_string(index) + "\x1f";
                            placeholder_messages[index].content = placeholders[index];
                        }
                        std::string placeholder_render;
                        if (all.all_error.empty() &&
                            !render_messages_to_text(placeholder_messages, req, /*add_generation_prompt=*/true,
                                                     placeholder_render, all.all_error)) {
                            all.all_error = "placeholder render failed: " + all.all_error;
                        }
                        if (all.all_error.empty()) {
                            const http_detail::DecodedPrompt decoded =
                                http_detail::decode_prompt_with_offsets(*drafter_tokenizer_, drafter_ids);
                            std::vector<std::pair<size_t, size_t>> chars;
                            if (http_detail::pflash_content_char_spans(placeholder_render, placeholders, contents,
                                                                       decoded.text, chars, all.all_error)) {
                                for (const auto & span : chars) {
                                    all.all_spans.push_back(http_detail::pflash_char_span_tokens(
                                        decoded.token_begin, decoded.text.size(), span.first, span.second));
                                }
                            }
                        }
                        if (!all.all_error.empty()) {
                            all.all_roles.clear();
                            all.all_spans.clear();
                        }
                    }
                    std::string spans;
                    for (const auto & span : request_probe_messages.human) {
                        spans += " [" + std::to_string(span.begin) + "," +
                            std::to_string(span.end) + ")";
                    }
                    std::string turn_spans;
                    for (const auto & span : request_probe_messages.recent) {
                        turn_spans += " [" + std::to_string(span.begin) + "," +
                            std::to_string(span.end) + ")";
                    }
                    std::fprintf(stderr,
                        "[pflash-request-probe] human messages=%zu mapped by %s:%s%s%s recent:%s\n",
                        request_probe_messages.human.size(), mapping,
                        spans.empty() ? " none" : spans.c_str(),
                        request_probe_messages.error.empty() ? "" : " error: ",
                        request_probe_messages.error.c_str(),
                        turn_spans.empty() ? " none" : turn_spans.c_str());
                    std::fflush(stderr);
                }
                // Query head under the chat parser (V2-A3): the latest human
                // message's prose blocks, wherever it sits (an agent's task
                // far back, a chat's last turn).
                if (experiment.query_head && tail_parser) {
                    std::vector<PFlashTokenSpan> latest;
                    std::string head_error;
                    map_human_messages(1, latest, head_error);
                    if (!latest.empty() && latest[0].end > latest[0].begin) {
                        human_query_content = latest[0];
                    }
                }
                if (experiment.query_ident != luce::pflash::PFlashIdentQuery::Off) {
                    // Identifier query: the content of the last turns that
                    // precede the generation prompt (system turns excluded),
                    // markup tokens blanked (pflash_ident_query.h).
                    const std::vector<PFlashTokenSpan> regions =
                        recent_turns(luce::pflash::kIdentQueryTurns);
                    if (regions.empty()) {
                        request_probe_messages.ident_error = "no turns mapped";
                    } else {
                        std::vector<std::string> texts(drafter_ids.size());
                        std::vector<unsigned char> markup(drafter_ids.size(), 0);
                        for (const auto & region : regions) {
                            for (int t = region.begin; t < region.end; ++t) {
                                const int32_t id = drafter_ids[(size_t) t];
                                texts[(size_t) t] = drafter_tokenizer_->token_text(id);
                                markup[(size_t) t] = drafter_tokenizer_->is_added_token(id) ? 1 : 0;
                            }
                        }
                        request_probe_messages.ident_turns = (int) regions.size();
                        request_probe_messages.ident_tokens =
                            luce::pflash::pflash_ident_query_tokens(texts, markup, regions);
                    }
                    std::string spans;
                    for (const auto & region : regions) {
                        spans += " [" + std::to_string(region.begin) + "," +
                            std::to_string(region.end) + ")";
                    }
                    std::fprintf(stderr,
                        "[pflash-ident-query] turns:%s identifier tokens=%zu%s%s\n",
                        spans.empty() ? " none" : spans.c_str(),
                        request_probe_messages.ident_tokens.size(),
                        request_probe_messages.ident_error.empty() ? "" : " error: ",
                        request_probe_messages.ident_error.c_str());
                    std::fflush(stderr);
                }
                required_instruction_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(required_instruction_spans));
                instruction_role_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(instruction_role_spans));
                system_spans =
                    http_detail::canonicalize_pflash_token_spans(
                        std::move(system_spans));
                std::string instruction_error;
                if (!luce::pflash::validate_pflash_instruction_spans(
                        required_instruction_spans,
                        (int) drafter_ids.size(), instruction_error) ||
                    !luce::pflash::validate_pflash_instruction_spans(
                        instruction_role_spans,
                        (int) drafter_ids.size(), instruction_error) ||
                    !luce::pflash::validate_pflash_instruction_spans(
                        system_spans,
                        (int) drafter_ids.size(), instruction_error)) {
                    return "PFlash strict selection instruction mapping failed: " +
                        instruction_error;
                }
            }
        } catch (const std::exception & error) {
            return std::string("PFlash retention normalization failed: ") +
                   error.what();
        }
    } else if (raw_text_input) {
        last_user_text = req.messages.get<std::string>();
    } else if (req.messages.is_array()) {
        for (int index = (int) req.messages.size() - 1; index >= 0; --index) {
            if (req.messages[index].value("role", "") != "user") continue;
            const auto & content = req.messages[index]["content"];
            if (content.is_string()) {
                last_user_text = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto & part : content) {
                    const std::string type = part.value("type", "");
                    if (type == "text" || type == "input_text" ||
                        type == "output_text") {
                        last_user_text += part.value("text", "");
                    }
                }
            }
            break;
        }
    }

    std::vector<int32_t> semantic_query_ids;
    std::vector<int32_t> expected_query_ids;
    http_detail::PflashQueryWindow query_window;
    if (!req.pflash_query.empty()) {
        // An explicit query replaces the message-tail heuristic; it must occur
        // inside the latest user content so the window maps onto real tokens.
        last_user_text = req.pflash_query;
        parser_selection_rule = "explicit_query";
    }
    if (!last_user_text.empty()) {
        semantic_query_ids = drafter_tokenizer_->encode(last_user_text);
    }
    // Unconfigured (legacy) chat mode derives the query the same way, from
    // the latest user turn's tail.
    if (!experiment.configured && req.pflash_query.empty() &&
        chat_turn.valid()) {
        const auto window = http_detail::pflash_tail_query_window(
            drafter_ids, experiment.query_tokens,
            chat_turn.content_end, chat_turn.content_begin);
        if (window.valid()) {
            query_span = {window.end - window.tokens, window.end};
            query_span_rule = "chat_user_tail";
        }
    }
    if (query_span.begin >= 0) {
        // The query span — explicit or chat-derived — was mapped onto the
        // prompt's own tokens and, under strict selection, pinned mandatory.
        // The scorer consumes the span's bounded tail window; the complete
        // span stays in the target prompt.
        parser_selection_rule = query_span_rule;
        query_window.end = query_span.end;
        query_window.tokens = (std::min)(
            experiment.query_tokens, query_span.end - query_span.begin);
        expected_query_ids.assign(
            drafter_ids.begin() + (query_window.end - query_window.tokens),
            drafter_ids.begin() + query_window.end);
    } else if (experiment.configured && (raw_text_input || tail_parser)) {
        // Content located, but no query span (a parser without a derived
        // query, or selection inactive): score the content's tail.
        parser_selection_rule = raw_text_input ? "content_tail" : "prompt_tail";
        query_window = http_detail::pflash_tail_query_window(
            drafter_ids, experiment.query_tokens,
            query_content_end, query_content_begin);
    } else if (!semantic_query_ids.empty()) {
        if (experiment.configured) parser_selection_rule = "semantic_suffix";
        query_window = http_detail::find_pflash_query_window(
            drafter_ids, semantic_query_ids,
            experiment.configured ? experiment.query_tokens : 8,
            query_content_end,
            experiment.configured ? query_content_begin : 0,
            /*anchored=*/ req.pflash_query.empty());
        if (experiment.configured && query_window.valid()) {
            const auto matched_end =
                semantic_query_ids.end() - query_window.trailing_trimmed;
            expected_query_ids.assign(
                matched_end - query_window.tokens, matched_end);
        }
    }

    // Query head (PFLASH_SELECT_QUERY_HEAD=1): the user's own prose around
    // pasted material -- a question before the paste, the one after it --
    // becomes query windows, kept verbatim. The trailing prose block replaces
    // the fixed-width tail window; without paste structure nothing changes.
    std::vector<PFlashTokenSpan> extra_query_spans;
    // Under the chat parser the query stays the prompt's end (and the latest
    // turn's tail); the head plan runs on the latest HUMAN message and its
    // blocks -- the trailing one included -- become extra query windows,
    // kept verbatim. Its trailing block replaces the turn-tail window when
    // that window lies inside the same message (a chat's last turn).
    const bool chat_query_head = tail_parser && human_query_content.begin >= 0;
    const int head_begin = chat_query_head ? human_query_content.begin : query_content_begin;
    const int head_end = chat_query_head ? human_query_content.end : query_content_end;
    if (experiment.selection_active && experiment.query_head &&
        req.pflash_query.empty() && query_window.valid() &&
        (chat_query_head || !tail_parser) &&
        head_begin >= 0 && head_end > head_begin) {
        const auto plan = http_detail::pflash_query_head_plan(
            *drafter_tokenizer_, drafter_ids, head_begin,
            head_end, experiment.query_head_tokens,
            experiment.query_tail_tokens);
        if (chat_query_head) {
            auto blocks = plan.extra;
            if (plan.tail.begin >= 0 && plan.tail.end > plan.tail.begin) {
                blocks.push_back(plan.tail);
                if (turn_query_span.begin >= 0 && turn_query_span.begin < head_end &&
                    turn_query_span.end > head_begin) {
                    turn_query_span = {-1, -1};
                }
            }
            for (auto & span : blocks) extra_query_spans.push_back(span);
            extra_query_spans = http_detail::canonicalize_pflash_token_spans(
                std::move(extra_query_spans));
        } else if (plan.tail.begin >= 0 && plan.tail.end > plan.tail.begin) {
            query_window.end = plan.tail.end;
            query_window.tokens = plan.tail.end - plan.tail.begin;
            query_window.trailing_trimmed = 0;
            expected_query_ids.assign(drafter_ids.begin() + plan.tail.begin,
                                      drafter_ids.begin() + plan.tail.end);
        }
        const int query_begin = query_window.end - query_window.tokens;
        if (chat_query_head) {
            std::vector<PFlashTokenSpan> inside;
            for (const auto & span : extra_query_spans) {
                if (span.end <= query_begin && span.end > span.begin) inside.push_back(span);
            }
            extra_query_spans = std::move(inside);
        }
        for (const auto & span : chat_query_head ? std::vector<PFlashTokenSpan>{} : plan.extra) {
            if (span.end <= query_begin && span.end > span.begin) {
                extra_query_spans.push_back(span);
            }
        }
        if (!extra_query_spans.empty()) {
            auto pinned = required_instruction_spans;
            pinned.insert(pinned.end(), extra_query_spans.begin(), extra_query_spans.end());
            pinned = http_detail::canonicalize_pflash_token_spans(std::move(pinned));
            std::string pin_error;
            if (!luce::pflash::validate_pflash_instruction_spans(
                    pinned, (int) drafter_ids.size(), pin_error)) {
                return "PFlash query head mapping failed: " + pin_error;
            }
            required_instruction_spans = std::move(pinned);
        }
        std::string windows;
        for (const auto & span : extra_query_spans) {
            windows += " [" + std::to_string(span.begin) + "," + std::to_string(span.end) + ")";
        }
        std::fprintf(stderr,
            "[pflash-query-head] structured=%d head=%s/%d tail=%d query=[%d,%d) extra=%zu%s\n",
            (int) plan.structured, plan.head_rule.c_str(), plan.head_tokens,
            plan.tail_tokens, query_begin, query_window.end,
            extra_query_spans.size(), windows.c_str());
        std::fflush(stderr);
    }

    if (pflash_unified_) {
        // The unified view takes over after the shared query and pins.
        ModelBackend::CompressRequest unified_request;
        auto pins = required_instruction_spans;
        pins.insert(pins.end(), system_spans.begin(), system_spans.end());
        pins.insert(pins.end(), instruction_role_spans.begin(), instruction_role_spans.end());
        unified_request.required_instruction_spans =
            http_detail::canonicalize_pflash_token_spans(std::move(pins));
        unified_request.query_suffix_candidates = query_suffix_candidates;
        unified_request.history_query_spans = history_query_spans;
        unified_request.keep_query_spans = keep_query_spans;
        unified_request.turn_query_span = turn_query_span;
        unified_request.extra_query_spans = extra_query_spans;
        unified_request.request_messages = request_probe_messages;
        if (query_window.valid()) {
            unified_request.score_query_end = query_window.end;
            unified_request.score_query_tokens = query_window.tokens;
        }
        unified_request.input_ids = drafter_ids;
        std::string not_ready;
        if (!messages_input) not_ready = "not_messages";
        else if (!experiment.selection_active) not_ready = "no_strict_selection";
        else if (!query_window.valid()) not_ready = "no_query";
        else if (!chat_turn.valid()) not_ready = "turns_unparsed";
        else if (config_.pflash_remote_drafter) not_ready = "remote_drafter";
        else if (!http_detail::pflash_selection_gives_lifts(experiment)) not_ready = "unscored_selection";
        else if (unified_messages.empty()) not_ready = "messages_unreadable";
        std::string handback;
        auto unified_error = apply_unified_view(req, prepared, chat_turn, unified_messages,
                                                std::move(unified_request), experiment.chunk_size, not_ready,
                                                handback);
        if (handback.empty()) return unified_error;
        // Handed back: the chat view below serves this request as it would without PFLASH_UNIFIED.
        prepared.unified_handback = handback;
    }

    // Strict selection spends the keep ratio on the droppable tokens only:
    // what it keeps anyway (instructions, tools, the query and its turn's
    // envelope, the generation prompt) is already cheap -- a stable system
    // prefix hits the prefix cache from the second turn on -- and must not
    // exhaust the budget of the history it rides with.
    int kept_tokens = 0;
    json admission_stats;   // cache-aware admission inputs (null when off)
    http_detail::PflashRegionPlan region_plan;
    // A tool session's view (PFLASH_AGENT_PASTE=1): it only continues
    // (serve_pflash_chat_view keep_history).
    bool keep_history_view = false;
    // Tool sessions under cache admission: PFlash never compresses the
    // agent's history or tool output. Tool activity (tools defined, or an
    // assistant tool call / tool result in the history) is read once and
    // only when a rule asks for it.
    const bool tool_session_rules =
        config_.pflash_mode == ServerConfig::PflashMode::AUTO &&
        http_detail::pflash_cache_admission_enabled();
    const bool raw_fits = config_.max_ctx <= 0 ||
        prompt_tokens + req.max_output <= config_.max_ctx;
    int tool_activity_state = -1;   // -1 not read, 0 none, 1 tools
    std::string tool_error;
    const auto tool_activity = [&] {
        if (tool_activity_state < 0) {
            tool_activity_state = 0;
            // Tools defined: a tool session whatever the messages.
            if (http_detail::pflash_has_tool_activity(req.tools, {})) {
                tool_activity_state = 1;
                return true;
            }
            try {
                tool_activity_state = http_detail::pflash_has_tool_activity(
                    req.tools,
                    // No tool-memory replay: only roles and tool calls are
                    // read, and the lookup must not touch the memory a
                    // second time.
                    normalize_chat_messages(
                        req.messages, req.format, tool_memory_,
                        /*replay_tool_memory=*/false)) ? 1 : 0;
            } catch (const std::exception & e) {
                // Unreadable messages: the rules do not apply.
                tool_error = e.what();
            }
        }
        return tool_activity_state == 1;
    };
    const auto count_keep_history = [this] (const char * decision) {
        std::lock_guard<std::mutex> lk(pflash_failure_mu_);
        ++pflash_keep_history_counts_[decision];
    };
    // The raw prompt, full prefill, for a tool session nothing may be
    // compressed in: counted with the raw fallbacks (reason keep_history) and
    // never refused. A raw prompt over the context then gets the
    // context-overflow error, as with full prefill. ``new_droppable`` < 0:
    // not measured.
    const auto serve_keep_raw = [&] (int new_droppable, const char * why) {
        count_keep_history("keep_history");
        {
            std::lock_guard<std::mutex> lk(pflash_failure_mu_);
            ++pflash_fallback_served_;
            ++pflash_fallback_reasons_["keep_history"];
        }
        prepared.pflash_stats = {{"admission", admission_stats}};
        prepared.pflash_stats["pflash_fallback"] = {
            {"reason", "keep_history"},
            {"prompt_tokens", prompt_tokens},
        };
        if (new_droppable >= 0) {
            prepared.pflash_stats["pflash_fallback"]["new_droppable"] = new_droppable;
        }
        std::fprintf(stderr,
            "[pflash-keep-history] serving the raw prompt (%d tokens): %s, "
            "newest user content droppable~%d, threshold %d%s\n",
            prompt_tokens, why, new_droppable, config_.pflash_threshold,
            raw_fits ? "" : "; the raw prompt does not fit the context");
        std::fflush(stderr);
    };
    // By default a tool session is served raw: nothing in it is compressed.
    // PFLASH_AGENT_PASTE=1 lets PFlash compress one thing, the newest turn
    // when it is a user message with a threshold's worth of droppable tokens
    // (a pasted document), below; that needs strict selection and a located
    // query, so without them the session is served raw as well.
    if (tool_session_rules && tool_activity() &&
        !(http_detail::pflash_agent_paste_enabled() &&
          experiment.selection_active && query_window.valid())) {
        const bool paste = http_detail::pflash_agent_paste_enabled();
        int newest = -1;
        const char * newest_kind = messages_input && chat_turn.valid()
            ? http_detail::pflash_keep_history_scope(chat_turn.turns, newest)
            : "unparsed";
        admission_stats = {{"decision", "keep_history"}, {"raw_fits", raw_fits},
                           {"keep_history", {{"in_scope", true},
                                             {"newest", newest_kind ? newest_kind : "user"},
                                             {"paste", paste}}}};
        serve_keep_raw(-1, paste ? "tool session without strict selection or a query"
                                 : "tool session (PFLASH_AGENT_PASTE off)");
        return {};
    }
    if (experiment.selection_active && query_window.valid()) {
        const int input_tokens = (int) drafter_ids.size();
        const int query_begin = query_window.end - query_window.tokens;
        const auto kept_with = [&] (
                const std::vector<PFlashTokenSpan> & spans) {
            return http_detail::pflash_kept_tokens(
                input_tokens, experiment.chunk_size, query_begin,
                query_window.end, spans, !query_suffix_candidates);
        };
        const auto target_estimate = [&] (int drafter_tokens) {
            return (int) std::ceil((double) prompt_tokens *
                (double) drafter_tokens / (double) input_tokens);
        };
        const auto merged = [&] (bool with_instructions) {
            auto spans = required_instruction_spans;
            spans.insert(spans.end(), system_spans.begin(), system_spans.end());
            if (with_instructions) {
                spans.insert(spans.end(), instruction_role_spans.begin(),
                             instruction_role_spans.end());
            }
            return http_detail::canonicalize_pflash_token_spans(
                std::move(spans));
        };
        const auto fits = [&] (int drafter_tokens) {
            return config_.max_ctx <= 0 ||
                target_estimate(drafter_tokens) + req.max_output <=
                    config_.max_ctx;
        };
        auto kept_spans = merged(/*with_instructions=*/true);
        kept_tokens = kept_with(kept_spans);
        // Developer messages and tool definitions that alone overflow the
        // context are data (a document pasted into them), not a preamble:
        // they compete for the budget against the query like any other
        // context. The system prompt keeps its pin whatever its size.
        if (!fits(kept_tokens) && !instruction_role_spans.empty()) {
            std::fprintf(stderr,
                "[pflash-select] kept instructions do not fit the context "
                "(~%d + %d > %d target tokens); scoring developer and tool "
                "spans as context\n",
                target_estimate(kept_tokens), req.max_output, config_.max_ctx);
            kept_spans = merged(/*with_instructions=*/false);
            kept_tokens = kept_with(kept_spans);
        }
        if (!fits(kept_with(system_spans))) {
            return "PFlash strict selection: the system prompt alone does not "
                "fit the context (~" +
                std::to_string(target_estimate(kept_with(system_spans))) +
                " + " + std::to_string(req.max_output) + " > " +
                std::to_string(config_.max_ctx) +
                " target tokens); PFlash does not compress system prompts";
        }
        required_instruction_spans = std::move(kept_spans);
        // Auto mode compresses when the droppable part is long enough, not
        // the whole prompt: a large system prompt plus a short chat has
        // nothing worth selecting.
        const int droppable_target =
            prompt_tokens - target_estimate(kept_tokens);
        // Cache-aware admission: a conversation PFlash has not compressed
        // yet stays raw while the reader's restorable prefix covers all but
        // a threshold's worth of its droppable tokens, or already holds a
        // threshold's worth of them. A conversation with a view keeps
        // today's rule below (the view owns its continuation).
        if (config_.pflash_mode == ServerConfig::PflashMode::AUTO &&
            http_detail::pflash_cache_admission_enabled()) {
            http_detail::PflashChatView existing;
            const bool has_view = messages_input && chat_turn.valid() &&
                pflash_views_.find(req.prompt_tokens, drafter_ids, existing);
            // A tool session here has PFLASH_AGENT_PASTE=1 (otherwise it was
            // served raw above): its history and tool output are still never
            // compressed. Only the newest turn, when it is a user message,
            // may be: its content alone, on its own budget, when its
            // droppable tokens reach the threshold. Everything else is served
            // raw, and a view is only continued. Chats without tools:
            // nothing is computed or recorded.
            json keep_history_stats;
            int keep_newest = -1;
            bool keep_scope = false;
            if (tool_activity()) {
                keep_scope = true;
                const bool parsed = messages_input && chat_turn.valid();
                const char * newest_kind = parsed
                    ? http_detail::pflash_keep_history_scope(chat_turn.turns, keep_newest)
                    : "unparsed";
                keep_history_stats = {{"in_scope", true},
                                      {"newest", newest_kind ? newest_kind : "user"},
                                      {"paste", true}};
            } else if (!tool_error.empty()) {
                std::fprintf(stderr,
                    "[pflash-keep-history] messages not readable (%s); rule skipped\n",
                    tool_error.c_str());
            }
            // Droppable target tokens of a turn's content (the pinned query
            // and instruction spans inside it excluded).
            const auto content_droppable = [&] (const http_detail::PflashChatTurn & turn) {
                const int length = turn.content_end - turn.content_begin;
                return target_estimate((std::max)(0, length -
                    http_detail::pflash_span_tokens_within(
                        required_instruction_spans, turn.content_begin,
                        turn.content_end)));
            };
            if (keep_scope && !(messages_input && chat_turn.valid())) {
                // A tool session whose turns cannot be located: nothing can
                // be told apart from the history, so nothing is compressed.
                admission_stats = {{"view", false}, {"decision", "keep_history"},
                                   {"raw_fits", raw_fits},
                                   {"keep_history", keep_history_stats}};
                serve_keep_raw(0, "turns not parsed");
                return {};
            }
            if (has_view && keep_scope) {
                // A tool session with a view (the raw history and any earlier
                // pastes as served): the view continues. A newest user
                // message over the threshold is compressed on its own after
                // the cached view, whatever PFLASH_ARRIVE; anything else --
                // a tool output of any size included -- is appended verbatim.
                admission_stats = {{"view", true}};
                int new_droppable = 0;
                bool region = false;
                if (keep_newest >= 0) {
                    const auto & newest = chat_turn.turns[(size_t) keep_newest];
                    new_droppable = content_droppable(newest);
                    region = newest.role_begin >= existing.drafter_gen_begin &&
                        new_droppable >= config_.pflash_threshold;
                    if (region) {
                        region_plan = {true, "new_content",
                                       {{newest.content_begin, newest.content_end}},
                                       existing.drafter_gen_begin,
                                       existing.view_gen_begin, input_tokens, true, 0};
                    }
                    keep_history_stats["new_begin"] = newest.content_begin;
                    keep_history_stats["new_end"] = newest.content_end;
                }
                keep_history_view = true;
                keep_history_stats["decision"] = region ? "new_content" : "view";
                keep_history_stats["new_droppable"] = new_droppable;
                keep_history_stats["base"] = "view";
                admission_stats["keep_history"] = keep_history_stats;
                count_keep_history(region ? "new_content" : "view");
                std::fprintf(stderr,
                    "[pflash-keep-history] %s on the view: newest %s droppable~%d "
                    "threshold=%d\n",
                    region ? "new_content" : "view",
                    keep_newest >= 0 ? "user content" : "turn not a user message (appended)",
                    new_droppable, config_.pflash_threshold);
            } else if (has_view) {
                admission_stats = {{"view", true}};
                if (!keep_history_stats.is_null()) {
                    admission_stats["keep_history"] = keep_history_stats;
                }
                // Arrival: a large new chunk on a compressed conversation is
                // compressed on its own; the cached view is served as it is.
                const int new_droppable = target_estimate((std::max)(0,
                    (input_tokens - existing.drafter_gen_begin) -
                    http_detail::pflash_span_tokens_within(
                        required_instruction_spans, existing.drafter_gen_begin,
                        input_tokens)));
                if (http_detail::pflash_arrive_enabled() &&
                    new_droppable >= config_.pflash_threshold) {
                    region_plan = {true, "arrive",
                                   {{existing.drafter_gen_begin, input_tokens}},
                                   existing.drafter_gen_begin,
                                   existing.view_gen_begin, input_tokens, true, 0};
                }
            } else {
                const auto restorable = cache_measured
                    ? *req.pflash_cached_prefix
                    : restorable_prefix_tokens(
                          req.prompt_tokens, req.disk_cache_policy);
                const int cached_target = restorable.tokens;
                const int cached_drafter = prompt_tokens > 0
                    ? (std::min)(input_tokens, (int) std::floor(
                          (double) input_tokens * (double) cached_target /
                          (double) prompt_tokens))
                    : 0;
                const int cached_pinned = http_detail::pflash_span_tokens_within(
                    required_instruction_spans, 0, cached_drafter);
                const int cached_droppable = cached_drafter > 0
                    ? target_estimate((std::max)(0, cached_drafter - cached_pinned))
                    : 0;
                const int uncached_droppable =
                    (std::max)(0, droppable_target - cached_droppable);
                auto admission = http_detail::pflash_cache_admission(
                    uncached_droppable, cached_droppable,
                    config_.pflash_threshold, raw_fits);
                // Agent history, no view: the history is served raw -- from
                // the prefix cache, or prefilled -- and only a newest user
                // message over the threshold is compressed (new_content, a
                // region plan on a raw base); otherwise the whole prompt is
                // served raw (keep_history; a newest tool output of any size
                // included). Under-threshold stays as it is (raw).
                int keep_new_droppable = 0;
                int raw_base = -1;
                if (keep_scope) {
                    const http_detail::PflashChatTurn * newest = keep_newest >= 0
                        ? &chat_turn.turns[(size_t) keep_newest] : nullptr;
                    keep_new_droppable = newest ? content_droppable(*newest) : 0;
                    const auto before = admission;
                    admission = http_detail::pflash_keep_history_admission(
                        admission, keep_new_droppable, config_.pflash_threshold,
                        http_detail::pflash_arrive_enabled());
                    if (admission == http_detail::PflashAdmission::NewContent) {
                        // The served history must be the raw prompt's own
                        // tokens (the prefix cache restores them, and full
                        // prefill would serve them): fail closed to raw when
                        // the two tokenizers' parses do not line up.
                        ChatMarkers markers;
                        raw_base = newest && resolve_chat_markers(tokenizer_, markers)
                            ? http_detail::pflash_raw_base_target(
                                  tokenizer_, markers, req.prompt_tokens,
                                  *drafter_tokenizer_, drafter_ids,
                                  chat_turn.turns, keep_newest)
                            : -1;
                        if (raw_base < 0) {
                            admission = http_detail::PflashAdmission::KeepHistory;
                            keep_history_stats["raw_base_failed"] = true;
                        }
                    }
                    keep_history_stats["decision_before"] =
                        http_detail::pflash_admission_name(before);
                    keep_history_stats["fired"] = admission != before;
                    if (newest) {
                        keep_history_stats["history_end"] = newest->role_begin;
                        keep_history_stats["new_begin"] = newest->content_begin;
                        keep_history_stats["new_end"] = newest->content_end;
                    }
                    keep_history_stats["new_droppable"] = keep_new_droppable;
                    keep_history_stats["base"] = raw_base >= 0 ? "raw" : "none";
                    if (raw_base >= 0) keep_history_stats["raw_base_tokens"] = raw_base;
                }
                admission_stats = {
                    {"view", false},
                    {"decision", http_detail::pflash_admission_name(admission)},
                    {"cached_tokens", cached_target},
                    {"cached_droppable", cached_droppable},
                    {"uncached_droppable", uncached_droppable},
                    {"droppable", droppable_target},
                    {"threshold", config_.pflash_threshold},
                    {"raw_fits", raw_fits},
                };
                if (!keep_history_stats.is_null()) {
                    admission_stats["keep_history"] = keep_history_stats;
                }
                // Disk cache off: no source field, the record is unchanged.
                const bool disk_cache_on = !disk_cache_.disabled();
                if (disk_cache_on) admission_stats["cached_source"] = restorable.source;
                std::fprintf(stderr,
                    "[pflash-admission] %s cached=%d cached_droppable~%d "
                    "uncached_droppable~%d droppable~%d threshold=%d%s%s\n",
                    http_detail::pflash_admission_name(admission),
                    cached_target, cached_droppable, uncached_droppable,
                    droppable_target, config_.pflash_threshold,
                    disk_cache_on ? " source=" : "",
                    disk_cache_on ? restorable.source : "");
                if (admission != http_detail::PflashAdmission::Compress) {
                    // Arrival on a raw conversation the cache holds: compress
                    // the large uncached chunk only; otherwise it stays raw.
                    if (admission == http_detail::PflashAdmission::NewContent) {
                        const auto & newest = chat_turn.turns[(size_t) keep_newest];
                        region_plan = {true, "new_content",
                                       {{newest.content_begin, newest.content_end}},
                                       newest.role_begin, raw_base, input_tokens,
                                       false, 0, /*raw_base=*/true};
                        count_keep_history("new_content");
                        std::fprintf(stderr,
                            "[pflash-keep-history] new_content: history [0,%d) served raw "
                            "(%d target tokens), new user content [%d,%d) droppable~%d "
                            ">= threshold %d\n",
                            newest.role_begin, raw_base, newest.content_begin,
                            newest.content_end, keep_new_droppable,
                            config_.pflash_threshold);
                    } else if (http_detail::pflash_arrive_enabled() &&
                        admission == http_detail::PflashAdmission::WarmCache) {
                        region_plan = {true, "arrive", {{cached_drafter, input_tokens}},
                                       0, 0, input_tokens, false, 0};
                    } else {
                        prepared.pflash_stats = {{"admission", admission_stats}};
                        if (admission == http_detail::PflashAdmission::KeepHistory) {
                            // Nothing to compress in a tool session but its
                            // history: the raw prompt, full prefill.
                            serve_keep_raw(keep_new_droppable,
                                keep_history_stats.value("raw_base_failed", false)
                                    ? "raw base mismatch"
                                    : (keep_newest >= 0 ? "newest user content under the threshold"
                                                        : "newest turn not a user message"));
                        }
                        return {};
                    }
                }
            }
            if (region_plan.active) {
                // Everything outside the regions is kept as it is served:
                // the selector spends the budget inside the regions only.
                auto mandatory = required_instruction_spans;
                const auto outside = http_detail::pflash_complement_token_spans(
                    region_plan.regions, input_tokens);
                mandatory.insert(mandatory.end(), outside.begin(), outside.end());
                mandatory = http_detail::canonicalize_pflash_token_spans(
                    std::move(mandatory));
                std::string region_error;
                if (!luce::pflash::validate_pflash_instruction_spans(
                        mandatory, input_tokens, region_error)) {
                    return "PFlash region plan mapping failed: " + region_error;
                }
                required_instruction_spans = std::move(mandatory);
                kept_tokens = kept_with(required_instruction_spans);
                region_plan.region_droppable =
                    target_estimate((std::max)(0, input_tokens - kept_tokens));
                admission_stats["region"] = {
                    {"mode", region_plan.mode},
                    {"regions", [&] {
                        json out = json::array();
                        for (const auto & span : region_plan.regions) {
                            out.push_back({span.begin, span.end});
                        }
                        return out;
                    }()},
                    {"cut_raw", region_plan.cut_raw},
                    {"cut_view", region_plan.cut_view},
                    {"tail_after", region_plan.tail_after},
                    {"region_droppable", region_plan.region_droppable},
                };
                std::fprintf(stderr,
                    "[pflash-region] %s regions=%zu cut=%d/%d tail_after=%d "
                    "region_droppable~%d view=%d\n",
                    region_plan.mode.c_str(), region_plan.regions.size(),
                    region_plan.cut_raw, region_plan.cut_view,
                    region_plan.tail_after, region_plan.region_droppable,
                    (int) region_plan.has_view);
            }
        }
        if (!region_plan.active &&
            config_.pflash_mode == ServerConfig::PflashMode::AUTO &&
            droppable_target < config_.pflash_threshold) {
            std::fprintf(stderr,
                "[pflash] skip-compress (droppable ~%d < threshold %d; "
                "kept %d of %d drafter tokens)\n",
                droppable_target, config_.pflash_threshold, kept_tokens,
                input_tokens);
            return {};
        }
    }

    ModelBackend::CompressRequest compress_request;
    compress_request.input_ids = std::move(drafter_ids);
    compress_request.required_instruction_spans =
        std::move(required_instruction_spans);
    compress_request.query_suffix_candidates = query_suffix_candidates;
    compress_request.history_query_spans = history_query_spans;
    compress_request.keep_query_spans = keep_query_spans;
    compress_request.turn_query_span = turn_query_span;
    compress_request.extra_query_spans = extra_query_spans;
    compress_request.request_messages = request_probe_messages;
    compress_request.keep_ratio = http_detail::resolve_pflash_keep_ratio(
        pflash_keep_ratio(config_, region_plan.active
            ? (std::max)(1, region_plan.region_droppable) : prompt_tokens),
        req.session_id, sessions_);
    if (experiment.selection_active && query_window.valid()) {
        const double effective = http_detail::pflash_effective_keep_ratio(
            (int) compress_request.input_ids.size(), kept_tokens,
            compress_request.keep_ratio);
        std::fprintf(stderr,
            "[pflash-select] kept=%d droppable=%d keep_ratio=%.6f "
            "effective=%.6f\n",
            kept_tokens,
            (int) compress_request.input_ids.size() - kept_tokens,
            (double) compress_request.keep_ratio, effective);
        compress_request.keep_ratio = (float) effective;
    }
    if (query_window.valid()) {
        compress_request.score_query_end = query_window.end;
        compress_request.score_query_tokens = query_window.tokens;
        if (experiment.configured) {
            const int query_begin = query_window.end - query_window.tokens;
            json instruction_spans = json::array();
            for (const auto & span :
                    compress_request.required_instruction_spans) {
                instruction_spans.push_back({span.begin, span.end});
            }
            const json provenance = {
                {"schema_version", 1},
                {"input_kind", parser_input_kind},
                {"selection_rule", parser_selection_rule},
                {"query_parser",
                 luce::pflash::pflash_query_parser_name(
                     experiment.query_parser)},
                {"input_tokens", (int) compress_request.input_ids.size()},
                {"input_fingerprint_fnv1a64",
                 http_detail::pflash_token_fingerprint(
                     compress_request.input_ids)},
                {"content_begin", query_content_begin},
                {"content_end", query_content_end},
                {"query_begin", query_begin},
                {"query_end", query_window.end},
                {"query_span_begin", query_span.begin},
                {"query_span_end", query_span.end},
                {"query_suffix_candidates", query_suffix_candidates},
                {"history_queries", history_query_spans.size()},
                {"turn_query_begin", turn_query_span.begin},
                {"turn_query_end", turn_query_span.end},
                {"extra_query_spans", [&] {
                    json spans = json::array();
                    for (const auto & span : extra_query_spans) {
                        spans.push_back({span.begin, span.end});
                    }
                    return spans;
                }()},
                {"requested_query_tokens", experiment.query_tokens},
                {"required_text_count", req.pflash_required.size()},
                {"expected_query_ids", expected_query_ids},
                {"required_instruction_spans", instruction_spans},
            };
            std::fprintf(stderr, "[pflash-parser] %s\n",
                         provenance.dump().c_str());
            std::fflush(stderr);
        }
        std::fprintf(stderr,
            "[pflash] scorer query mapped to drafter tokens [%d,%d); "
            "rendered suffix=%zu tokens\n",
            query_window.end - query_window.tokens, query_window.end,
            compress_request.input_ids.size() - (size_t) query_window.end);
    } else {
        std::fprintf(stderr,
            "[pflash] ERROR: scorer query mapping failed; refusing compression\n");
        return "PFlash scorer query mapping failed";
    }
    compress_request.drafter_path = config_.pflash_drafter_path;
    compress_request.drafter_gpu = config_.pflash_drafter_gpu;
    compress_request.skip_park = config_.pflash_skip_park;
    const auto residency = resolve_draft_residency_action(
        config_.draft_residency,
        DraftResidencyContext{
            DraftResidencyUse::PFlashCompress,
            config_.lazy_draft,
            !config_.draft_path.empty(),
        });
    compress_request.residency_action = residency;

    // The selector budget is counted in drafter tokens, but the ceiling is
    // enforced on the re-encoded target-token prompt. Vocabulary mismatches
    // between the two tokenizers can inflate the re-encode past the ceiling,
    // so retry with a tightened keep ratio; fail closed if it persists.
    int target_ceiling = experiment.selection_active
        ? http_detail::pflash_target_token_ceiling(
            prompt_tokens, compress_request.keep_ratio)
        : -1;
    // Request stage 2 widens the keep budget x1.5 (STAGE2-CONTRACT.md section 5 step 5): the ceiling follows, once.
    bool stage2_ceiling_widened = false;
    if (experiment.selection_active && target_ceiling < 0) {
        return "PFlash strict selection target-token ceiling is invalid";
    }
    const float requested_keep_ratio = compress_request.keep_ratio;

    // A turn the conversation's view serves without scoring -- the same
    // prompt again, or a small follow-up appended verbatim with recall off
    // -- skips the drafter altogether.
    if (experiment.selection_active && messages_input && chat_turn.valid() &&
        !config_.pflash_remote_drafter && !region_plan.active) {
        std::vector<int32_t> served;
        json view_stats;
        if (serve_pflash_chat_view(
                req, compress_request.input_ids, chat_turn, nullptr, nullptr,
                served, prepared.snapshot_cut, view_stats, keep_history_view)) {
            prepared.tokens = std::move(served);
            prepared.compressed = true;
            prepared.pflash_stats = {
                {"compress_ms", 0.0},
                {"drafter_input_tokens", compress_request.input_ids.size()},
                {"query_rule", parser_selection_rule},
                {"view", view_stats},
                {"drafter_fingerprint_fnv1a64",
                 http_detail::pflash_token_fingerprint(compress_request.input_ids)},
            };
            if (!admission_stats.is_null()) prepared.pflash_stats["admission"] = admission_stats;
            trace_pflash_served(req, prepared);
            return {};
        }
    }

    ModelBackend::CompressResult result;
    std::vector<int32_t> final_tokens;
    const auto compress_started = std::chrono::steady_clock::now();
    int join_overhead = 0;
    int ceiling_tightening = 0;   // tokens taken off the selector target so far (cumulative over retries)
    for (int attempt = 0; ; ++attempt) {
        result = {};
        if (config_.pflash_remote_drafter) {
            if (!pflash_remote_.active() &&
                !pflash_remote_.start(config_.pflash_remote.ipc_bin,
                                      config_.pflash_drafter_path,
                                      config_.pflash_drafter_gpu,
                                      config_.pflash_remote.work_dir)) {
                return "remote PFlash drafter start failed";
            }
            result.ok = pflash_remote_.compress(
                compress_request.input_ids, compress_request.keep_ratio,
                result.compressed_ids,
                compress_request.score_query_end,
                compress_request.score_query_tokens,
                compress_request.required_instruction_spans);
            if (residency == DraftResidencyAction::ReleaseAfterUse) {
                pflash_remote_.close();
            }
        } else {
            result = backend_.compress(compress_request);
        }

        if (!result.ok || result.compressed_ids.empty()) {
            if (!config_.pflash_remote_drafter) {
                const char * detail = luce_last_error();
                prepared.pflash_failure_detail = detail ? detail : "";
            }
            return config_.pflash_remote_drafter
                ? "remote PFlash drafter compression failed"
                : "PFlash compression failed";
        }
        // Stage 2 widened the budget past the prompt: it is served raw (below).
        if (result.raw_fits) break;
        if (result.budget_widened && !stage2_ceiling_widened && target_ceiling >= 0) {
            target_ceiling = (std::min)(prompt_tokens, target_ceiling + target_ceiling / 2);
            stage2_ceiling_widened = true;
        }

        std::string compressed_text =
            drafter_tokenizer_->decode(result.compressed_ids);
        join_overhead = 0;
        // Kept pieces that were not adjacent
        // in the prompt are joined by a paragraph break when neither side
        // already has one, so a cut does not glue two passages into one
        // run-on line ("...other bands.Document 1:").
        if (http_detail::pflash_paragraph_join() && !result.kept_spans.empty()) {
            const int plain = (int) tokenizer_.encode(compressed_text).size();
            compressed_text = http_detail::pflash_join_kept_spans(
                *drafter_tokenizer_, compress_request.input_ids,
                result.kept_spans);
            // The breaks are layout, not retained context: the ceiling
            // bounds what the selection kept.
            join_overhead = (std::max)(
                0, (int) tokenizer_.encode(compressed_text).size() - plain);
        }

        // Compression is allowed to be lossy, but the active user query must
        // survive. Re-append short queries when fewer than 80% of their tokens do.
        if (!experiment.selection_active && !last_user_text.empty()) {
            int query_kept = 0;
            if (!semantic_query_ids.empty()) {
                int query_index = (int) semantic_query_ids.size() - 1;
                for (int kept_index = (int) result.compressed_ids.size() - 1;
                     kept_index >= 0 && query_index >= 0; --kept_index) {
                    if (result.compressed_ids[kept_index] == semantic_query_ids[query_index]) {
                        ++query_kept;
                        --query_index;
                    }
                }
            }
            const float survival = (float) query_kept /
                (std::max)(1, (int) semantic_query_ids.size());
            std::fprintf(stderr,
                "[pflash] query survival: %d/%d (%.0f%%)\n",
                query_kept, (int) semantic_query_ids.size(), survival * 100.0f);
            if (survival < 0.80f && (int) semantic_query_ids.size() < 1000) {
                compressed_text += "\n" + last_user_text;
                std::fprintf(stderr,
                    "[pflash] query below 80%% — re-appended full query (%d tokens)\n",
                    (int) semantic_query_ids.size());
            } else if (survival < 0.80f) {
                std::fprintf(stderr,
                    "[pflash] query below 80%% but too large to re-append (%d tokens)\n",
                    (int) semantic_query_ids.size());
            }
        }

        final_tokens = tokenizer_.encode(compressed_text);
        if (!experiment.selection_active ||
            (int) final_tokens.size() - join_overhead <= target_ceiling) {
            break;
        }
        const int overflow =
            (int) final_tokens.size() - join_overhead - target_ceiling;
        // Each retry tightens the selector target by its own overflow ON TOP OF the earlier retries (defect
        // fix, 9 Oct: the retry used to restart from the requested ratio each time, so a smaller second
        // overflow LOOSENED the ratio again and the third attempt repeated the first: 11584 > 11567 with probe
        // pins). The first retry is unchanged.
        const float retry_ratio = http_detail::pflash_ceiling_retry_keep_ratio(
            requested_keep_ratio, target_ceiling, overflow, ceiling_tightening);
        if (attempt >= 2 || retry_ratio <= 0.0f) {
            break;
        }
        compress_request.keep_ratio = retry_ratio;
        std::fprintf(stderr,
            "[pflash-select] final prompt %zu exceeds ceiling %d "
            "(re-encode overshoot); retrying with keep_ratio %.6f\n",
            final_tokens.size(), target_ceiling,
            (double) compress_request.keep_ratio);
        std::fflush(stderr);
    }
    if (result.raw_fits) {
        std::fprintf(stderr,
            "[pflash-request-stage2] widened budget %d covers the %zu-token prompt: serving it raw\n",
            result.stage2_budget_widened, compress_request.input_ids.size());
        std::fflush(stderr);
        prepared.pflash_stats = {{"stage2", {{"widened", true}, {"raw_fits", true},
                                             {"budget", result.stage2_budget},
                                             {"budget_widened", result.stage2_budget_widened}}}};
        if (!admission_stats.is_null()) prepared.pflash_stats["admission"] = admission_stats;
        prepared.compressed = false;
        prepared.tokens = req.prompt_tokens;
        prepared.snapshot_cut = -1;
        return {};
    }
    if (experiment.selection_active) {
        std::fprintf(stderr,
            "[pflash-select] final target tokens=%zu ceiling=%d\n",
            final_tokens.size(), target_ceiling);
        std::fflush(stderr);
        if ((int) final_tokens.size() - join_overhead > target_ceiling) {
            return "PFlash strict selection final prompt exceeds target-token ceiling "
                "(" + std::to_string(final_tokens.size()) + " > " +
                std::to_string(target_ceiling) + ")";
        }
    }
    // Relevance-spread fallback (PFLASH_FALLBACK_SPREAD, opt-in): diffuse
    // relevance over the scored segments -> full prefill of the raw prompt
    // through the failure-policy (D5) path, reason "spread".
    json spread_record;
    if (experiment.fallback_spread > 0.0) {
        if (!result.spread_valid && !region_plan.active) {
            return "PFlash relevance spread unavailable";
        }
        const auto decision = http_detail::pflash_spread_decision(
            experiment.fallback_spread, result.spread_valid, result.spread,
            region_plan.active);
        const bool fires = decision.fires;
        spread_record = {{"spread", result.spread},
                         {"spread_threshold", experiment.fallback_spread},
                         {"spread_k", result.spread_k},
                         {"fired", fires}};
        if (decision.skipped) {
            spread_record["skipped"] = decision.skipped;
            spread_record["spread_valid"] = result.spread_valid;
            std::fprintf(stderr,
                "[pflash-spread] spread=%.6f (k=%d): no decision on a region plan (%s)\n",
                result.spread, result.spread_k, region_plan.mode.c_str());
            std::fflush(stderr);
        } else if (fires) {
            if (!effective_prompt_overflows(prompt_tokens, -1, req.max_output,
                                            config_.max_ctx)) {
                size_t forgotten = 0;
                if (messages_input) {
                    forgotten = pflash_views_.forget(req.prompt_tokens);
                }
                spread_record["views_forgotten"] = forgotten;
                std::fprintf(stderr,
                    "[pflash-spread] spread=%.6f >= %.6f (k=%d): full prefill of the raw "
                    "prompt (%d tokens), views forgotten=%zu\n",
                    result.spread, experiment.fallback_spread, result.spread_k,
                    prompt_tokens, forgotten);
                std::fflush(stderr);
                prepared.pflash_spread_fallback = spread_record;
                char message[160];
                std::snprintf(message, sizeof(message),
                    "PFlash relevance spread fallback (spread %.6f >= %.6f)",
                    result.spread, experiment.fallback_spread);
                return message;
            }
            spread_record["refused"] = "raw_exceeds_max_ctx";
            std::fprintf(stderr,
                "[pflash-spread] spread=%.6f >= %.6f but the raw prompt (%d tokens) does "
                "not fit max_ctx %d: serving the compressed prompt\n",
                result.spread, experiment.fallback_spread, prompt_tokens, config_.max_ctx);
            std::fflush(stderr);
        } else {
            std::fprintf(stderr, "[pflash-spread] spread=%.6f < %.6f (k=%d)\n",
                         result.spread, experiment.fallback_spread, result.spread_k);
            std::fflush(stderr);
        }
    }
    prepared.pflash_stats = {
        {"compress_ms", std::round(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - compress_started).count() * 10.0) / 10.0},
        {"drafter_input_tokens", compress_request.input_ids.size()},
        {"kept_tokens", kept_tokens},
        {"keep_ratio", compress_request.keep_ratio},
        {"compressed_tokens", final_tokens.size()},
        {"query_rule", parser_selection_rule},
        {"history_queries", history_query_spans.size()},
        {"scorer_resume", result.scorer_resume},
        {"scorer_new_tokens", result.scorer_new_tokens},
        {"scorer_forward_ms", std::round(result.scorer_forward_s * 10000.0) / 10.0},
    };
    if (!spread_record.is_null()) prepared.pflash_stats["spread"] = spread_record;
    if (result.budget_widened) {
        prepared.pflash_stats["stage2"] = {{"widened", true}, {"raw_fits", false},
                                           {"budget", result.stage2_budget},
                                           {"budget_widened", result.stage2_budget_widened},
                                           {"target_ceiling", target_ceiling}};
    }
    if (region_plan.active) {
        std::vector<int32_t> served;
        if (!result.kept_spans.empty() && serve_pflash_region_view(
                req, compress_request.input_ids, chat_turn, region_plan,
                result.kept_spans, served, prepared.snapshot_cut,
                prepared.pflash_stats["view"])) {
            final_tokens = std::move(served);
        } else {
            // Never serve a partly built region view: the raw prompt is what
            // the conversation would have served without the plan.
            std::fprintf(stderr,
                "[pflash-region] %s could not be served; serving the raw prompt\n",
                region_plan.mode.c_str());
            prepared.pflash_stats = {{"admission", admission_stats},
                                     {"region_failed", region_plan.mode}};
            prepared.compressed = false;
            prepared.tokens = req.prompt_tokens;
            prepared.snapshot_cut = -1;
            return {};
        }
    } else {
        bool viewed = false;
        if (experiment.selection_active && messages_input && chat_turn.valid() &&
            !result.kept_spans.empty()) {
            std::vector<int32_t> served;
            viewed = serve_pflash_chat_view(
                req, compress_request.input_ids, chat_turn, &final_tokens,
                &result.kept_spans, served,
                prepared.snapshot_cut, prepared.pflash_stats["view"],
                keep_history_view);
            if (viewed) final_tokens = std::move(served);
        }
        if (!viewed && keep_history_view) {
            // Agent history whose view cannot continue: the raw prompt
            // (never a fresh whole-prompt selection), counted with the raw
            // fallbacks, reason keep_history.
            std::fprintf(stderr,
                "[pflash-keep-history] the view cannot continue; serving the raw "
                "prompt (%d tokens)\n", prompt_tokens);
            std::fflush(stderr);
            {
                std::lock_guard<std::mutex> lk(pflash_failure_mu_);
                ++pflash_fallback_served_;
                ++pflash_fallback_reasons_["keep_history"];
                ++pflash_keep_history_counts_["view_raw"];
            }
            prepared.pflash_stats = {{"admission", admission_stats},
                                     {"pflash_fallback", {{"reason", "keep_history"},
                                                          {"prompt_tokens", prompt_tokens},
                                                          {"view", "not_continued"}}}};
            prepared.compressed = false;
            prepared.tokens = req.prompt_tokens;
            prepared.snapshot_cut = -1;
            return {};
        }
    }
    if (prepared.pflash_stats["view"].is_null() && !result.kept_spans.empty()) {
        std::vector<http_detail::PflashViewPiece> pieces;
        for (const auto & span : result.kept_spans) pieces.push_back({span.begin, span.end, false});
        prepared.pflash_stats["pieces"] = http_detail::pflash_view_pieces_json(pieces);
    }
    prepared.pflash_stats["drafter_fingerprint_fnv1a64"] =
        http_detail::pflash_token_fingerprint(compress_request.input_ids);
    if (!admission_stats.is_null()) prepared.pflash_stats["admission"] = admission_stats;
    prepared.tokens = std::move(final_tokens);
    prepared.compressed = true;
    trace_pflash_served(req, prepared);
    std::fprintf(stderr,
        "[pflash] %d -> %d -> %d tokens (%.1f%% kept)\n",
        prompt_tokens, (int) result.compressed_ids.size(),
        (int) prepared.tokens.size(),
        100.0 * prepared.tokens.size() / prompt_tokens);
    return {};
}

json HttpServer::pflash_failure_counters_json() const {
    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
    return {
        {"fail_closed", http_detail::pflash_fail_closed_from_env()},
        {"fallback_served", pflash_fallback_served_},
        {"fallback_refused", pflash_fallback_refused_},
        {"fallback_reasons", pflash_fallback_reasons_},
        {"refused_reasons", pflash_refused_reasons_},
    };
}

json HttpServer::pflash_unified_json() const {
    if (!pflash_unified_) return nullptr;
    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
    return {{"region_tools", pflash_region_tools_.identity},
            {"recall", pflash_unified_recall_},
            {"recall_gate", pflash_recall_gate_ > 0.0 ? json(pflash_recall_gate_) : json(nullptr)},
            {"views", pflash_unified_views_.size()},
            {"view_bytes", pflash_unified_views_.bytes()},
            {"disk_views", pflash_unified_disk_views_.size()},
            {"counts", pflash_unified_counts_}};
}

json HttpServer::pflash_keep_history_json() const {
    if (config_.pflash_mode != ServerConfig::PflashMode::AUTO ||
        !http_detail::pflash_cache_admission_enabled()) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
    return {{"paste", http_detail::pflash_agent_paste_enabled()},
            {"decisions", pflash_keep_history_counts_}};
}

void HttpServer::trace_pflash_served(
        const ParsedRequest & req, const PreparedPrompt & prepared) {
    const char * path = std::getenv("PFLASH_VIEW_TRACE_PATH");
    if (!path || !*path) return;
    json record = {
        {"schema_version", pflash_unified_ ? 3 : 2},
        {"kind", prepared.compressed ? "compressed" : "raw"},
        {"request_id", req.response_id},
        {"prompt_tokens", req.prompt_tokens.size()},
        {"served_tokens", prepared.tokens.size()},
        {"pflash", prepared.pflash_stats},
        {"served_text", tokenizer_.decode(prepared.tokens)},
    };
    if (!prepared.unified_handback.empty()) {
        if (!record["pflash"].is_object()) record["pflash"] = json::object();
        record["pflash"]["unified"] = {{"decision", "handback"}, {"reason", prepared.unified_handback}};
    }
    // Failure policy D5: a raw record served because compression failed says so.
    if (prepared.pflash_stats.is_object() && prepared.pflash_stats.contains("pflash_fallback")) {
        record["pflash_fallback"] = prepared.pflash_stats["pflash_fallback"];
    }
    std::ofstream out(path, std::ios::app);
    if (out) out << record.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
}

bool HttpServer::serve_pflash_chat_view(
        const ParsedRequest & req,
        const std::vector<int32_t> & drafter_ids,
        const http_detail::PflashChatTurnSpan & turn,
        const std::vector<int32_t> * fresh,
        const std::vector<PFlashTokenSpan> * kept_spans,
        std::vector<int32_t> & served,
        int & snapshot_cut,
        json & stats,
        bool keep_history) {
    snapshot_cut = -1;
    stats = nullptr;
    const bool compressed = fresh != nullptr && kept_spans != nullptr;
    const char * disabled = std::getenv("PFLASH_CHAT_VIEW");
    if (disabled && std::string(disabled) == "0") return false;
    const int input = (int) drafter_ids.size();
    if (turn.generation_begin <= 0 || turn.generation_begin >= input) {
        return false;
    }
    // The generation prompt, in target tokens: the raw prompt and every
    // served prompt end with it (strict selection keeps it verbatim).
    const auto generation = tokenizer_.encode(drafter_tokenizer_->decode(
        std::vector<int32_t>(drafter_ids.begin() + turn.generation_begin,
                             drafter_ids.end())));
    const auto ends_with_generation = [&generation] (
            const std::vector<int32_t> & tokens) {
        return !generation.empty() && tokens.size() > generation.size() &&
            std::equal(generation.begin(), generation.end(),
                       tokens.end() - (long) generation.size());
    };
    if (!ends_with_generation(req.prompt_tokens) ||
        (compressed && !ends_with_generation(*fresh))) {
        return false;
    }
    const int raw_gen_begin =
        (int) (req.prompt_tokens.size() - generation.size());

    http_detail::PflashChatView next;
    next.raw_tokens = req.prompt_tokens;
    next.raw_gen_begin = raw_gen_begin;
    next.drafter_ids = drafter_ids;
    next.drafter_gen_begin = turn.generation_begin;

    http_detail::PflashChatView view;
    const bool continues =
        pflash_views_.find(req.prompt_tokens, drafter_ids, view);
    const auto serve_fresh = [&] (const char * why, int turns) {
        next.view_tokens = *fresh;
        next.view_gen_begin = (int) (fresh->size() - generation.size());
        next.spans = *kept_spans;
        next.pieces.clear();
        for (const auto & span : *kept_spans) next.pieces.push_back({span.begin, span.end, false});
        next.turns = turns;
        snapshot_cut = next.view_gen_begin;
        std::fprintf(stderr,
            "[pflash-view] %s turn=%d served=%zu\n", why, turns, fresh->size());
        std::fflush(stderr);
        stats = {{"mode", why}, {"turn", turns}, {"served_tokens", fresh->size()},
                 {"fresh_tokens", fresh->size()},
                 {"pieces", http_detail::pflash_view_pieces_json(next.pieces)}};
        served = *fresh;
        pflash_views_.remember(std::move(next));
        return true;
    };
    if (continues && view.raw_tokens == req.prompt_tokens) {
        // The same prompt again (a retry): serve what was served.
        std::fprintf(stderr, "[pflash-view] repeat turn=%d served=%zu\n",
                     view.turns, view.view_tokens.size());
        std::fflush(stderr);
        stats = {{"mode", "repeat"}, {"turn", view.turns},
                 {"served_tokens", view.view_tokens.size()},
                 {"pieces", http_detail::pflash_view_pieces_json(view.pieces)}};
        if (compressed) stats["fresh_tokens"] = fresh->size();
        snapshot_cut = view.view_gen_begin;
        served = view.view_tokens;
        return true;
    }
    const bool usable = continues &&
        view.drafter_gen_begin < turn.generation_begin &&
        view.view_gen_begin > 0 &&
        (size_t) view.view_gen_begin <= view.view_tokens.size();
    // Agent history: never replace the conversation with a fresh selection;
    // the caller serves the raw prompt.
    if (!usable) return compressed && !keep_history && serve_fresh("fresh", 1);

    // What this turn adds to the conversation, in target tokens. A small
    // follow-up is appended verbatim, the way full prefill appends it; one
    // of PFLASH_CHAT_COMPRESS_NEW_TOKENS or more (a pasted document, a large
    // tool output) goes through the compressor, and only the new material
    // is compressed, so the view it extends stays cached.
    const int new_tokens = raw_gen_begin + (int) generation.size() -
        view.raw_gen_begin;
    const bool compress_new = !keep_history &&
        new_tokens >= http_detail::pflash_chat_compress_new_tokens();
    const bool new_question = turn.role_begin >= view.drafter_gen_begin;
    const bool recall = new_question && http_detail::pflash_chat_recall();
    if (!compressed && (compress_new || recall)) return false;

    // Recall: what a fresh selection for the new question keeps that the
    // view does not hold. Only a new user turn brings a new question; an
    // agent step (assistant call plus tool output) appends without
    // recalling. What is missing is appended, whatever its size, so the
    // cached view is never thrown away for a new topic; the view starts over
    // from the fresh selection only when it outgrows it (below).
    std::vector<PFlashTokenSpan> recalled;
    if (compressed && recall) {
        auto in_view = view.spans;
        in_view.push_back({view.drafter_gen_begin, input});
        in_view = http_detail::canonicalize_pflash_token_spans(std::move(in_view));
        const auto missing =
            http_detail::pflash_subtract_token_spans(*kept_spans, in_view);
        // Whole kept pieces: a passage the view holds only part of comes
        // back in one piece, in order, not as a fragment far from the rest.
        // Agent history: the piece is clipped to the content of the message
        // that holds the missing part (a compressed paste), so the excerpt
        // block never repeats raw history or this turn's own messages.
        for (const auto & span : *kept_spans) {
            if (keep_history) {
                for (const auto & message : turn.turns) {
                    const int lo = (std::max)(span.begin, message.content_begin);
                    const int hi = (std::min)((std::min)(span.end, message.content_end),
                                              view.drafter_gen_begin);
                    if (hi <= lo) continue;
                    for (const auto & part : missing) {
                        if (part.begin < hi && part.end > lo) {
                            recalled.push_back({lo, hi});
                            break;
                        }
                    }
                }
                continue;
            }
            for (const auto & part : missing) {
                if (part.begin < span.end && part.end > span.begin) {
                    recalled.push_back(span);
                    break;
                }
            }
        }
        recalled = http_detail::canonicalize_pflash_token_spans(std::move(recalled));
    }
    std::string recall_block;
    int recalled_tokens = 0;
    std::vector<std::string> role_markers;
    std::vector<std::string> end_markers;
    bool generic_roles = false;
    if (!recalled.empty()) {
        ChatMarkers markers;
        if (resolve_chat_markers(tokenizer_, markers)) {
            const auto seq_text = [this] (const std::vector<int32_t> & seq) {
                std::string text;
                for (const int32_t id : seq) text += tokenizer_.token_text(id);
                return text;
            };
            for (const auto & seq : markers.next_role_starts) {
                role_markers.push_back(seq_text(seq));
            }
            for (const auto & seq : markers.end_msg_seqs) {
                end_markers.push_back(seq_text(seq));
            }
            generic_roles = !markers.role_starts_delimit &&
                markers.family != "laguna";
        }
        std::string excerpts;
        for (const auto & span : recalled) {
            const std::string excerpt = http_detail::pflash_recall_excerpt(
                drafter_tokenizer_->decode(std::vector<int32_t>(
                    drafter_ids.begin() + span.begin,
                    drafter_ids.begin() + span.end)),
                role_markers, end_markers, generic_roles);
            if (excerpt.empty()) continue;
            if (!excerpts.empty()) excerpts += "\n\n";
            excerpts += excerpt;
            recalled_tokens += span.end - span.begin;
        }
        if (!excerpts.empty()) {
            recall_block = "[Earlier in this conversation]\n" + excerpts +
                "\n[End of earlier excerpts]\n\n";
        }
    }

    // This turn's new tokens from where the previous generation prompt
    // started: all of them, or the parts the fresh selection keeps when they
    // are compressed. Recalled excerpts open the new user turn's content,
    // after everything the target cached.
    const auto decode_range = [&] (int begin, int end) {
        return end > begin
            ? drafter_tokenizer_->decode(std::vector<int32_t>(
                  drafter_ids.begin() + begin, drafter_ids.begin() + end))
            : std::string();
    };
    std::vector<PFlashTokenSpan> delta_spans;
    if (compress_new) {
        delta_spans = http_detail::pflash_subtract_token_spans(
            *kept_spans, {{0, view.drafter_gen_begin}});
    } else {
        delta_spans.push_back({view.drafter_gen_begin, input});
    }
    const int split = new_question && !recall_block.empty()
        ? turn.content_begin : input;
    std::vector<PFlashTokenSpan> before_split;
    std::vector<PFlashTokenSpan> after_split;
    for (const auto & span : delta_spans) {
        if (span.begin < split) {
            before_split.push_back({span.begin, (std::min)(span.end, split)});
        }
        if (span.end > split) {
            after_split.push_back({(std::max)(span.begin, split), span.end});
        }
    }
    const auto join = [&] (const std::vector<PFlashTokenSpan> & spans) {
        if (compress_new && http_detail::pflash_paragraph_join()) {
            return http_detail::pflash_join_kept_spans(
                *drafter_tokenizer_, drafter_ids, spans);
        }
        std::string text;
        for (const auto & span : spans) text += decode_range(span.begin, span.end);
        return text;
    };
    const std::string delta = join(before_split) + recall_block + join(after_split);
    served.assign(view.view_tokens.begin(),
                  view.view_tokens.begin() + view.view_gen_begin);
    const auto delta_tokens = tokenizer_.encode(delta);
    served.insert(served.end(), delta_tokens.begin(), delta_tokens.end());
    if (!ends_with_generation(served)) {
        return compressed && !keep_history && serve_fresh("fresh", 1);
    }
    // Rebuild when the view outgrew what a fresh selection keeps, or the
    // context: the fresh prompt starts a new view, prefilled from scratch.
    const bool too_long = config_.max_ctx > 0 &&
        (int) served.size() + req.max_output > config_.max_ctx;
    // PFLASH_CHAT_REBUILD_RATIO (default 2; 0 = only at the context limit).
    const double rebuild_ratio = http_detail::pflash_chat_rebuild_ratio();
    // PFLASH_CHAT_REBUILD_MIN_TOKENS (default 0): a view smaller than this is
    // never rebuilt, so short chats keep their cache; long ones stay bounded.
    // Agent history: the view keeps the whole conversation however large it
    // grows next to a fresh selection; only the context limit rebuilds it.
    const bool outgrown = !keep_history && compressed && rebuild_ratio > 0.0 &&
        (double) served.size() > rebuild_ratio * (double) fresh->size() &&
        (int) served.size() >= http_detail::pflash_chat_rebuild_min_tokens();
    // Agent history: never rebuilt, not even at the context limit (a rebuild
    // compresses the history); the caller serves the raw prompt instead.
    if (too_long || outgrown) {
        return compressed && !keep_history && serve_fresh("rebuild", view.turns + 1);
    }

    auto spans = view.spans;
    spans.insert(spans.end(), delta_spans.begin(), delta_spans.end());
    spans.insert(spans.end(), recalled.begin(), recalled.end());
    // Provenance, in served order: the cached view, this turn's tokens
    // before the recall block, the recalled excerpts, the rest.
    // The cached view is served up to its generation prompt only: cut its
    // pieces at the raw generation-prompt start.
    next.pieces.clear();
    for (auto piece : view.pieces) {
        if (piece.begin >= view.drafter_gen_begin) continue;
        piece.end = (std::min)(piece.end, view.drafter_gen_begin);
        next.pieces.push_back(piece);
    }
    for (const auto & span : before_split) next.pieces.push_back({span.begin, span.end, false});
    if (!recall_block.empty()) {
        for (const auto & span : recalled) next.pieces.push_back({span.begin, span.end, true, view.turns + 1});
    }
    for (const auto & span : after_split) next.pieces.push_back({span.begin, span.end, false});
    next.view_tokens = served;
    next.view_gen_begin = (int) (served.size() - generation.size());
    next.spans = http_detail::canonicalize_pflash_token_spans(std::move(spans));
    next.turns = view.turns + 1;
    snapshot_cut = next.view_gen_begin;
    const char * mode = compress_new ? "continue-compressed" : "continue";
    std::fprintf(stderr,
        "[pflash-view] %s turn=%d served=%zu reused=%d new=%d delta=%zu "
        "recalled=%d fresh=%d\n",
        mode, next.turns, served.size(), view.view_gen_begin, new_tokens,
        delta_tokens.size(), recalled_tokens,
        compressed ? (int) fresh->size() : -1);
    std::fflush(stderr);
    stats = {{"mode", mode}, {"turn", next.turns},
             {"served_tokens", served.size()}, {"reused_tokens", view.view_gen_begin},
             {"new_tokens", new_tokens}, {"delta_tokens", delta_tokens.size()},
             {"recalled_tokens", recalled_tokens},
             {"pieces", http_detail::pflash_view_pieces_json(next.pieces)}};
    if (compressed) stats["fresh_tokens"] = fresh->size();
    if (keep_history) stats["keep_history"] = true;
    if (const char * trace = std::getenv("PFLASH_VIEW_TRACE_PATH"); trace && *trace) {
        // Provenance of a continued view (trace only): the raw drafter ids
        // after the cached prefix, so a reader rebuilds this request's raw
        // prompt from the previous one without a selection trace.
        stats["prefix_drafter_tokens"] = view.drafter_gen_begin;
        stats["drafter_tokens"] = input;
        stats["delta_ids"] = std::vector<int32_t>(drafter_ids.begin() + view.drafter_gen_begin, drafter_ids.end());
        if (!recall_block.empty()) {
            // The recall transformation's inputs, so a reader reproduces the
            // block exactly (pflash_recall_excerpt over each recall piece).
            stats["recall_markers"] = {{"role", role_markers}, {"end", end_markers},
                                       {"generic_role_lines", generic_roles}};
        }
    }
    pflash_views_.remember(std::move(next));
    return true;
}

bool HttpServer::serve_pflash_region_view(
        const ParsedRequest & req,
        const std::vector<int32_t> & drafter_ids,
        const http_detail::PflashChatTurnSpan & turn,
        const http_detail::PflashRegionPlan & plan,
        const std::vector<PFlashTokenSpan> & kept_spans,
        std::vector<int32_t> & served,
        int & snapshot_cut,
        json & stats) {
    snapshot_cut = -1;
    stats = nullptr;
    const int input = (int) drafter_ids.size();
    if (!plan.active || plan.regions.empty() || turn.generation_begin <= 0 ||
        turn.generation_begin >= input || plan.cut_raw < 0 ||
        plan.cut_raw > turn.generation_begin) {
        return false;
    }
    const auto generation = tokenizer_.encode(drafter_tokenizer_->decode(
        std::vector<int32_t>(drafter_ids.begin() + turn.generation_begin,
                             drafter_ids.end())));
    const auto ends_with_generation = [&generation] (
            const std::vector<int32_t> & tokens) {
        return !generation.empty() && tokens.size() > generation.size() &&
            std::equal(generation.begin(), generation.end(),
                       tokens.end() - (long) generation.size());
    };
    if (!ends_with_generation(req.prompt_tokens)) return false;
    http_detail::PflashChatView view;
    if (plan.has_view) {
        if (!pflash_views_.find(req.prompt_tokens, drafter_ids, view) ||
            plan.cut_view < 0 || plan.cut_view > (int) view.view_tokens.size()) {
            return false;
        }
    } else if (plan.raw_base) {
        // The raw prompt up to the cut stands in for a view: the earlier
        // conversation, served verbatim and held as one raw span.
        if (plan.cut_raw <= 0 || plan.cut_view <= 0 ||
            plan.cut_view > (int) req.prompt_tokens.size()) {
            return false;
        }
        view.view_tokens = req.prompt_tokens;
        view.spans = {{0, plan.cut_raw}};
        view.pieces = {{0, plan.cut_raw, false}};
    }
    const bool based = plan.has_view || plan.raw_base;
    // From the cut on: the regions as the selection keeps them, every other
    // raw token verbatim (mandatory, so the selection kept it as well).
    const auto outside = http_detail::pflash_complement_token_spans(plan.regions, input);
    const auto region_kept = http_detail::pflash_subtract_token_spans(
        http_detail::canonicalize_pflash_token_spans(
            std::vector<PFlashTokenSpan>(kept_spans)), outside);
    std::vector<PFlashTokenSpan> delta = region_kept;
    for (const auto & span : http_detail::pflash_subtract_token_spans(
             {{plan.cut_raw, input}}, plan.regions)) {
        delta.push_back(span);
    }
    delta = http_detail::pflash_subtract_token_spans(
        http_detail::canonicalize_pflash_token_spans(std::move(delta)),
        {{0, plan.cut_raw}});
    const int tail_after = (std::min)((std::max)(plan.tail_after, plan.cut_raw),
                                      turn.generation_begin);
    std::vector<PFlashTokenSpan> block_part;
    std::vector<PFlashTokenSpan> rest_part;
    for (const auto & span : delta) {
        if (span.begin < tail_after) {
            block_part.push_back({span.begin, (std::min)(span.end, tail_after)});
        }
        if (span.end > tail_after) {
            rest_part.push_back({(std::max)(span.begin, tail_after), span.end});
        }
    }
    const auto join = [&] (const std::vector<PFlashTokenSpan> & spans) {
        std::string text;
        for (const auto & span : spans) {
            if (span.end > span.begin) {
                text += drafter_tokenizer_->decode(std::vector<int32_t>(
                    drafter_ids.begin() + span.begin, drafter_ids.begin() + span.end));
            }
        }
        return text;
    };
    const auto block_tokens = tokenizer_.encode(join(block_part));
    const auto rest_tokens = tokenizer_.encode(join(rest_part));
    served.clear();
    if (based) {
        served.assign(view.view_tokens.begin(), view.view_tokens.begin() + plan.cut_view);
    }
    served.insert(served.end(), block_tokens.begin(), block_tokens.end());
    const int tail_view = (int) served.size();
    served.insert(served.end(), rest_tokens.begin(), rest_tokens.end());
    if (!ends_with_generation(served)) return false;
    if (config_.max_ctx > 0 && (int) served.size() + req.max_output > config_.max_ctx) {
        return false;
    }

    http_detail::PflashChatView next;
    next.raw_tokens = req.prompt_tokens;
    next.raw_gen_begin = (int) (req.prompt_tokens.size() - generation.size());
    next.drafter_ids = drafter_ids;
    next.drafter_gen_begin = turn.generation_begin;
    next.view_tokens = served;
    next.view_gen_begin = (int) (served.size() - generation.size());
    std::vector<PFlashTokenSpan> spans;
    if (based) {
        spans = http_detail::pflash_subtract_token_spans(
            http_detail::canonicalize_pflash_token_spans(
                std::vector<PFlashTokenSpan>(view.spans)), {{plan.cut_raw, input}});
        for (auto piece : view.pieces) {
            if (piece.begin >= plan.cut_raw) continue;
            piece.end = (std::min)(piece.end, plan.cut_raw);
            next.pieces.push_back(piece);
        }
    }
    spans.insert(spans.end(), delta.begin(), delta.end());
    next.spans = http_detail::canonicalize_pflash_token_spans(std::move(spans));
    for (const auto & span : delta) next.pieces.push_back({span.begin, span.end, false});
    next.turns = (plan.has_view ? view.turns : 0) + 1;
    snapshot_cut = next.view_gen_begin;
    int region_tokens = 0;
    for (const auto & span : plan.regions) region_tokens += span.end - span.begin;
    int region_kept_tokens = 0;
    for (const auto & span : region_kept) region_kept_tokens += span.end - span.begin;
    std::fprintf(stderr,
        "[pflash-view] %s turn=%d served=%zu reused=%d%s region=%d kept=%d\n",
        plan.mode.c_str(), next.turns, served.size(), based ? plan.cut_view : 0,
        plan.raw_base ? " (raw base)" : "", region_tokens, region_kept_tokens);
    std::fflush(stderr);
    stats = {{"mode", plan.mode}, {"turn", next.turns},
             {"served_tokens", served.size()},
             {"reused_tokens", plan.has_view ? plan.cut_view : 0},
             {"region_drafter_tokens", region_tokens},
             {"region_kept_drafter_tokens", region_kept_tokens},
             {"pieces", http_detail::pflash_view_pieces_json(next.pieces)}};
    if (plan.raw_base) stats["raw_base_tokens"] = plan.cut_view;
    if (const char * trace = std::getenv("PFLASH_VIEW_TRACE_PATH"); trace && *trace) {
        stats["cut_raw"] = plan.cut_raw;
        stats["drafter_tokens"] = input;
    }
    pflash_views_.remember(std::move(next));
    return true;
}

size_t HttpServer::forget_unified_views(const std::vector<int32_t> & raw_tokens) {
    if (!pflash_unified_) return 0;
    auto lineages = pflash_unified_views_.lineages_continued_by(raw_tokens);
    const auto on_disk = pflash_unified_disk_views_.lineages_continued_by(raw_tokens);
    lineages.insert(lineages.end(), on_disk.begin(), on_disk.end());
    std::sort(lineages.begin(), lineages.end());
    lineages.erase(std::unique(lineages.begin(), lineages.end()), lineages.end());
    for (const uint64_t lineage : lineages) {
        pflash_unified_views_.forget_lineage(lineage);
        pflash_unified_disk_views_.forget_lineage(lineage);
    }
    return lineages.size();
}

std::string HttpServer::apply_unified_view(
        const ParsedRequest & req, PreparedPrompt & prepared,
        const http_detail::PflashChatTurnSpan & turn,
        const std::vector<ChatMessage> & messages,
        ModelBackend::CompressRequest request, int chunk_size,
        const std::string & not_ready, std::string & handback) {
    namespace pu = pflash_unified;
    const std::vector<int32_t> & raw = req.prompt_tokens;
    const int prompt_tokens = (int) raw.size();
    json stats = {{"version", 1}};
    const auto count = [this] (const std::string & key) {
        std::lock_guard<std::mutex> lk(pflash_failure_mu_);
        ++pflash_unified_counts_[key];
    };
    // Full prefill of the raw prompt: nothing is paged and no view continues.
    const auto serve_raw = [&] (const std::string & reason) {
        count("raw." + reason);
        stats["decision"] = "raw";
        stats["reason"] = reason;
        prepared.pflash_stats = {{"unified", stats}};
        std::fprintf(stderr, "[pflash-unified] raw prompt (%d tokens): %s\n", prompt_tokens, reason.c_str());
        std::fflush(stderr);
        return std::string();
    };
    // The chat view serves what the unified view does not take; nothing here changed yet. Once it accepts the
    // request, no later turn continues a view of this conversation (prepare_prompt).
    const auto hand_back = [&] (const std::string & reason) {
        count("handback." + reason);
        handback = reason;
        std::fprintf(stderr, "[pflash-unified] handed back to the chat view (%d tokens): %s\n", prompt_tokens,
                     reason.c_str());
        std::fflush(stderr);
        return std::string();
    };
    if (!not_ready.empty()) return hand_back(not_ready);

    const std::vector<int32_t> & drafter_ids = request.input_ids;
    const int input = (int) drafter_ids.size();
    if (turn.generation_begin <= 0 || turn.generation_begin >= input) return hand_back("no_generation_prompt");
    // The generation prompt, in target tokens: the raw prompt and every served prompt end with it.
    const auto generation = tokenizer_.encode(drafter_tokenizer_->decode(
        std::vector<int32_t>(drafter_ids.begin() + turn.generation_begin, drafter_ids.end())));
    if (generation.empty() || generation.size() >= raw.size() ||
        !std::equal(generation.begin(), generation.end(), raw.end() - (long) generation.size())) {
        return hand_back("generation_mismatch");
    }
    const int raw_gen_begin = prompt_tokens - (int) generation.size();

    // Both tokenisations decode to one text; units are cut where both start a token.
    const auto td = http_detail::decode_prompt_with_offsets(tokenizer_, raw);
    const auto dd = http_detail::decode_prompt_with_offsets(*drafter_tokenizer_, drafter_ids);
    if (td.text != dd.text) return hand_back("text_mismatch");
    const std::string & text = td.text;
    // The first token starting exactly at ``at`` (the text's end maps to the token count), else -1.
    const auto token_at = [] (const http_detail::DecodedPrompt & decoded, size_t at) {
        const auto it = std::lower_bound(decoded.token_begin.begin(), decoded.token_begin.end(), at);
        if (it == decoded.token_begin.end()) {
            return at == decoded.text.size() ? (int) decoded.token_begin.size() : -1;
        }
        return *it == at ? (int) (it - decoded.token_begin.begin()) : -1;
    };
    // The first token starting at or after ``at``.
    const auto token_from = [] (const http_detail::DecodedPrompt & decoded, size_t at) {
        return (int) (std::lower_bound(decoded.token_begin.begin(), decoded.token_begin.end(), at) -
                      decoded.token_begin.begin());
    };
    const auto target_estimate = [&] (int drafter_tokens) {
        return (int) std::ceil((double) prompt_tokens * (double) drafter_tokens / (double) input);
    };
    const auto encode_len = [&] (const std::string & piece) { return (int) tokenizer_.encode(piece).size(); };
    const auto & pins = request.required_instruction_spans;
    const int query_end = request.score_query_end;
    const int query_begin = request.score_query_end - request.score_query_tokens;
    // The selector's own rule for a structurally required candidate (pflash_chunk_is_structurally_required).
    const auto pinned = [&] (int begin, int end) {
        if (begin < query_end && end > query_begin) return true;
        if (!request.query_suffix_candidates && end > query_end) return true;
        for (const auto & span : pins) {
            if (begin < span.end && end > span.begin) return true;
        }
        return false;
    };

    // The newest turn -- every message since the last reply: the run of user messages (a document sent on
    // its own, then the question), or the group of tool messages -- holds the candidates.
    struct Candidate {
        size_t message = 0;
        pu::RegionKind kind = pu::RegionKind::UserContent;
        std::string brief;
        std::string call_id;
        std::string skip;          // why it cannot be a region; "" = it may be
        bool located = false;
        size_t cb = 0, ce = 0;
        int db = 0, de = 0, tb = 0, te = 0;
        pu::Lines lines;
        bool lines_ready = false;
    };
    std::vector<Candidate> newest;
    const size_t last = messages.size() - 1;
    if (messages[last].role == "user") {
        size_t first = last;
        while (first > 0 && messages[first - 1].role == "user") --first;
        for (size_t index = first; index <= last; ++index) {
            Candidate c;
            c.message = index;
            newest.push_back(std::move(c));
        }
    } else if (messages[last].role == "tool") {
        size_t first = last;
        while (first > 0 && messages[first - 1].role == "tool") --first;
        const ChatMessage * caller =
            first > 0 && messages[first - 1].role == "assistant" ? &messages[first - 1] : nullptr;
        for (size_t index = first; index <= last; ++index) {
            Candidate c;
            c.message = index;
            c.kind = pu::RegionKind::ToolOutput;
            const std::string & id = messages[index].tool_call_id;
            int calls = 0;
            int results = 0;
            const ChatToolCall * call = nullptr;
            if (caller && !id.empty()) {
                for (const auto & entry : caller->tool_calls) {
                    if (entry.id == id) {
                        ++calls;
                        call = &entry;
                    }
                }
                for (size_t other = first; other <= last; ++other) {
                    if (messages[other].tool_call_id == id) ++results;
                }
            }
            if (calls != 1 || results != 1) {
                c.skip = "unpaired";
            } else {
                c.call_id = id;
                c.brief = pu::call_brief(call->name, call->arguments);
                if (!pflash_region_tools_.listed(call->name)) c.skip = "unlisted";
            }
            newest.push_back(std::move(c));
        }
    }
    // Their exact content in the prompt text, from one render with a placeholder per newest message.
    if (!newest.empty()) {
        std::vector<ChatMessage> placeholder_messages = messages;
        std::vector<std::string> placeholders(messages.size());
        std::vector<std::string> contents(messages.size());
        for (const auto & c : newest) {
            placeholders[c.message] = "\x1e" "PFLASH-UNIFIED-" + std::to_string(c.message) + "\x1f";
            contents[c.message] = messages[c.message].content;
            placeholder_messages[c.message].content = placeholders[c.message];
        }
        std::string rendered;
        std::string error;
        std::vector<std::pair<size_t, size_t>> chars;
        if (render_messages_to_text(placeholder_messages, req, /*add_generation_prompt=*/true, rendered, error) &&
            http_detail::pflash_content_char_spans(rendered, placeholders, contents, text, chars, error)) {
            for (auto & c : newest) {
                c.located = true;
                c.cb = chars[c.message].first;
                c.ce = chars[c.message].second;
                c.db = http_detail::token_at_offset(dd, c.cb);
                c.de = token_from(dd, c.ce);
                c.tb = http_detail::token_at_offset(td, c.cb);
                c.te = token_from(td, c.ce);
            }
        } else {
            count("unlocated");
            std::fprintf(stderr, "[pflash-unified] newest turn not located (%s): nothing is paged\n",
                         error.c_str());
            for (auto & c : newest) c.skip = "unlocated";
        }
    }
    const auto candidate_lines = [&] (Candidate & c) -> const pu::Lines & {
        if (!c.lines_ready) {
            c.lines = pu::detect_lines(text, c.cb, c.ce);
            c.lines_ready = true;
        }
        return c.lines;
    };

    pu::View view;
    bool has_view = pflash_unified_views_.find(raw, drafter_ids, pflash_unified_config_, view);
    // A view the RAM store no longer holds (a restart, or its eviction) may be on disk: a longer one wins.
    if (pflash_unified_disk_views_.enabled()) {
        const size_t ram_len = has_view ? (size_t) (std::max)(0, view.raw_gen_begin) : 0;
        pu::View stored;
        bool loaded = pflash_unified_disk_views_.find(raw, drafter_ids, pflash_unified_config_, ram_len, stored);
        // A view read from disk is consistent in itself (view_from_json); its regions must also be this request's
        // bytes, and its unit cuts the token starts they were taken at, in both tokenisations.
        const auto matches_text = [&] (const pu::View & v) {
            for (const auto & region : v.regions) {
                if (region.ce > text.size() ||
                    pu::sha1_hex(text.substr(region.cb, region.ce - region.cb)) != region.content_sha) {
                    return false;
                }
                const auto & cuts = region.layout.cuts;
                for (size_t u = 0; u + 1 < cuts.size(); ++u) {
                    if (token_at(td, cuts[u]) != region.unit_tb[u] || token_at(td, cuts[u + 1]) != region.unit_te[u] ||
                        token_at(dd, cuts[u]) != region.unit_db[u] || token_at(dd, cuts[u + 1]) != region.unit_de[u]) {
                        return false;
                    }
                }
            }
            return true;
        };
        if (loaded && !matches_text(stored)) {
            std::fprintf(stderr, "[pflash-unified] disk view of lineage %llu does not match the prompt: dropped\n",
                         (unsigned long long) stored.lineage);
            std::fflush(stderr);
            pflash_unified_disk_views_.forget_lineage(stored.lineage);
            count("disk_view_rejected");
            loaded = false;
        }
        if (loaded) {
            count("disk_view");
            stats["disk_view"] = true;
            view = std::move(stored);
            has_view = true;
        }
    }
    // A repeat serves what was served only when the view holds every span this request pins (a pflash_required
    // text added on a retry may name lines the view left out); otherwise the request starts a new view.
    if (has_view && view.raw_tokens == raw && view.drafter_ids == drafter_ids) {
        bool served = true;
        for (const auto & span : pins) {
            for (const auto & region : view.regions) {
                for (size_t u = 0; u < region.unit_db.size(); ++u) {
                    served = served && !(span.begin < region.unit_de[u] && span.end > region.unit_db[u] &&
                                         !region.held[u] && !region.mandatory[u]);
                }
            }
        }
        if (!served) {
            count("repeat.pins_unserved");
            has_view = false;
        }
    }
    const bool found_view = has_view;
    if (has_view && view.raw_tokens == raw && view.drafter_ids == drafter_ids) {
        // The same request again: what was served.
        count("repeat");
        stats["decision"] = "repeat";
        stats["turn"] = view.turns;
        stats["served_tokens"] = view.view_tokens.size();
        prepared.tokens = view.view_tokens;
        prepared.compressed = view.view_tokens != raw;
        prepared.unified_view = true;
        prepared.snapshot_cut = view.view_gen_begin;
        prepared.pflash_stats = {{"unified", stats}, {"compress_ms", 0.0},
                                 {"drafter_input_tokens", input}};
        if (prepared.compressed) trace_pflash_served(req, prepared);
        std::fprintf(stderr, "[pflash-unified] repeat turn=%d served=%zu\n", view.turns, view.view_tokens.size());
        std::fflush(stderr);
        return {};
    }
    if (has_view && !(view.drafter_gen_begin < turn.generation_begin && view.raw_gen_begin <= raw_gen_begin &&
                      view.view_gen_begin > 0 && view.view_gen_begin <= (int) view.view_tokens.size())) {
        count("reset.unusable");
        stats["reset"] = "unusable";
        has_view = false;
    }
    // A conversation the disk session cache holds (a restarted server, or a session written out on eviction) counts
    // as cached, as in the chat view. Disk cache off: no cached record, the stats are unchanged.
    const auto restorable_prefix = restorable_prefix_tokens(raw, req.disk_cache_policy);
    const int restorable = restorable_prefix.tokens;
    if (!disk_cache_.disabled()) stats["cached"] = {{"tokens", restorable}, {"source", restorable_prefix.source}};

    for (int pass = 0; pass < 2; ++pass) {
        const bool continues = has_view && pass == 0;
        const int new_from = continues ? view.drafter_gen_begin : 0;
        std::vector<pu::Region> held_regions = continues ? view.regions : std::vector<pu::Region>{};

        // Admission: eligible, new, uncached, big, not a re-read.
        json admission = json::array();
        std::vector<size_t> region_candidates;
        std::vector<size_t> verbatim;
        for (size_t k = 0; k < newest.size(); ++k) {
            Candidate & c = newest[k];
            std::string why = c.skip;
            int droppable = 0;
            if (why.empty() && c.db < new_from) why = "not_new";
            if (why.empty() && c.tb < restorable) why = "cached";
            if (why.empty()) {
                droppable = target_estimate((std::max)(0, (c.de - c.db) -
                    http_detail::pflash_span_tokens_within(pins, c.db, c.de)));
                if (droppable < config_.pflash_threshold) why = "small";
            }
            if (why.empty() && candidate_lines(c).count() < 5) why = "no_lines";
            if (why.empty() && c.kind == pu::RegionKind::ToolOutput) {
                const auto hashes = pu::line_hashes(text, candidate_lines(c));
                for (const auto & region : held_regions) {
                    if (pu::match_reread(hashes, region.hashes).is_reread()) {
                        why = "reread";
                        break;
                    }
                }
            }
            admission.push_back({{"message", c.message},
                                 {"kind", c.kind == pu::RegionKind::ToolOutput ? "tool_output" : "user_content"},
                                 {"decision", why.empty() ? "region" : why},
                                 {"droppable", droppable}});
            if (why.empty()) {
                region_candidates.push_back(k);
            } else {
                verbatim.push_back(k);
            }
        }

        // A conversation the view would start: when the part it can never page -- the uncached, unpinned history
        // before the newest turn, and newest content it cannot cut into lines -- is a threshold's worth, the chat
        // view takes the request (its cache admission compresses such a prompt) instead of a raw prefill of it.
        // Newest content the view serves verbatim by design (unlisted tool outputs, small messages) does not count.
        if (!continues) {
            const int uncached_from = (std::min)(turn.generation_begin, (int) std::floor(
                (double) restorable * (double) input / (double) (std::max)(1, prompt_tokens)));
            const auto unpinned = [&] (int begin, int end) {
                begin = (std::max)(begin, uncached_from);
                return end > begin ? (end - begin) - http_detail::pflash_span_tokens_within(pins, begin, end) : 0;
            };
            int newest_begin = turn.generation_begin;
            for (const auto & c : newest) {
                if (c.located) newest_begin = (std::min)(newest_begin, c.db);
            }
            int cannot_page = unpinned(0, newest_begin);
            for (size_t k = 0; k < newest.size(); ++k) {
                if (admission[k].value("decision", "") == "no_lines") cannot_page += unpinned(newest[k].db, newest[k].de);
            }
            if (target_estimate(cannot_page) >= config_.pflash_threshold) {
                // Once the chat view accepts it, the view this turn would have continued goes, with its lineage.
                return hand_back(found_view ? "reset_uncached" : "uncached");
            }
        }

        // Recall trigger: a new user question on a view with regions.
        bool recall = false;
        int recall_at = -1;
        if (continues && pflash_unified_recall_ && !held_regions.empty() && !newest.empty() &&
            newest.back().kind == pu::RegionKind::UserContent && newest.back().located &&
            newest.back().db >= view.drafter_gen_begin) {
            recall_at = token_at(td, newest.back().cb);
            // Gate arms: no drafter pass for a question when every unit of every region is already held.
            bool unheld = !(pflash_recall_gate_ > 0.0);
            for (const auto & region : held_regions) {
                unheld = unheld || std::find(region.held.begin(), region.held.end(), 0) != region.held.end();
            }
            if (recall_at < view.raw_gen_begin) {
                count("recall.unplaceable");
            } else if (!unheld) {
                count("recall.complete");
                stats["recall_gate"] = {{"decision", "complete"}};
            } else {
                recall = true;
            }
        }

        // One drafter pass scores the regions to page and, at a question, the earlier regions.
        std::vector<std::pair<PFlashTokenSpan, double>> lifts;
        ModelBackend::CompressResult result;
        bool scored = false;
        double compress_ms = 0.0;
        if (!region_candidates.empty() || recall) {
            std::vector<PFlashTokenSpan> scored_spans;
            for (size_t k : region_candidates) scored_spans.push_back({newest[k].db, newest[k].de});
            if (recall) {
                for (const auto & region : held_regions) scored_spans.push_back({region.db, region.de});
            }
            scored_spans = http_detail::canonicalize_pflash_token_spans(std::move(scored_spans));
            // Everything outside the scored regions is kept: the selector spends its budget inside them.
            auto mandatory = pins;
            const auto outside = http_detail::pflash_complement_token_spans(scored_spans, input);
            mandatory.insert(mandatory.end(), outside.begin(), outside.end());
            mandatory = http_detail::canonicalize_pflash_token_spans(std::move(mandatory));
            const int kept = http_detail::pflash_kept_tokens(input, chunk_size, query_begin, query_end, mandatory,
                                                             !request.query_suffix_candidates);
            const float ratio = http_detail::resolve_pflash_keep_ratio(
                pflash_keep_ratio(config_, (std::max)(1, target_estimate((std::max)(0, input - kept)))),
                req.session_id, sessions_);
            ModelBackend::CompressRequest call = request;
            call.required_instruction_spans = std::move(mandatory);
            call.keep_ratio = (float) http_detail::pflash_effective_keep_ratio(input, kept, ratio);
            call.drafter_path = config_.pflash_drafter_path;
            call.drafter_gpu = config_.pflash_drafter_gpu;
            call.skip_park = config_.pflash_skip_park;
            call.residency_action = resolve_draft_residency_action(
                config_.draft_residency,
                DraftResidencyContext{DraftResidencyUse::PFlashCompress, config_.lazy_draft,
                                      !config_.draft_path.empty()});
            const auto started = std::chrono::steady_clock::now();
            result = backend_.compress(call);
            compress_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
            if (result.ok && !result.candidate_lifts.empty()) {
                lifts = result.candidate_lifts;
                scored = true;
            } else {
                const char * detail = result.ok ? "no candidate scores" : luce_last_error();
                count(result.ok ? "drafter.no_lifts" : "drafter.failed");
                stats["drafter_error"] = detail ? detail : "";
                // PFLASH_FAIL_CLOSED=1 refuses the request, as a failed compression on the chat view; otherwise the
                // newest content is served verbatim and the view continues.
                if (http_detail::pflash_fail_closed_from_env()) {
                    prepared.pflash_failure_detail = detail ? detail : "";
                    return "PFlash unified view: the drafter pass gave no scores";
                }
                std::fprintf(stderr, "[pflash-unified] drafter pass gave no scores (%s): nothing paged or recalled\n",
                             detail ? detail : "");
                std::fflush(stderr);
            }
        }
        // The request probe's own pins (the question it found, its recency pin) stay whole, as in the chat view's
        // selection. An earlier region kept its question's units when it was paged.
        const auto probe_pinned = [&] (int begin, int end) {
            for (const auto & span : result.probe_pins) {
                if (begin < span.end && end > span.begin) return true;
            }
            return false;
        };
        // A unit's score: the token-weighted mean lift of the candidates over it.
        const auto unit_score = [&] (int begin, int end) {
            double sum = 0.0;
            double weight = 0.0;
            for (const auto & lift : lifts) {
                const int lo = (std::max)(begin, lift.first.begin);
                const int hi = (std::min)(end, lift.first.end);
                if (hi > lo) {
                    sum += lift.second * (double) (hi - lo);
                    weight += (double) (hi - lo);
                }
            }
            return weight > 0.0 ? sum / weight : std::nan("");
        };
        // A region's cap: the release curve on its droppable tokens (kept in the region); a pass whose stage 2
        // widened the budget widens it once, paging and recall alike.
        const auto base_cap = [&] (int droppable) {
            const float ratio = http_detail::resolve_pflash_keep_ratio(
                pflash_keep_ratio(config_, (std::max)(1, droppable)), req.session_id, sessions_);
            return (int) std::floor((double) ratio * (double) droppable);
        };
        const auto widened_cap = [&] (int cap, int droppable) {
            return result.budget_widened ? (std::min)(droppable, cap + cap / 2) : cap;
        };

        // Paging, per region: units between clean line cuts, admitted by score under the cap.
        struct Splice {
            int begin = 0;                   // raw target tokens [begin, end) replaced by ``tokens``
            int end = 0;
            std::vector<int32_t> tokens;
            std::vector<pu::Piece> pieces;   // relative to ``tokens``
        };
        std::vector<Splice> splices;
        std::vector<pu::Region> new_regions;
        const int region_base = (int) held_regions.size();
        for (size_t slot = 0; slot < region_candidates.size(); ++slot) {
            const size_t k = region_candidates[slot];
            Candidate & c = newest[k];
            const auto verbatim_because = [&] (const std::string & why) {
                admission[k]["decision"] = why;
                count("verbatim." + why);
                verbatim.push_back(k);
            };
            if (!scored) {
                verbatim_because("unscored");
                continue;
            }
            const pu::Lines & lines = candidate_lines(c);
            std::vector<size_t> common;
            {
                const auto t0 = std::lower_bound(td.token_begin.begin(), td.token_begin.end(), lines.begin);
                const auto t1 = std::upper_bound(td.token_begin.begin(), td.token_begin.end(), lines.end);
                const auto d0 = std::lower_bound(dd.token_begin.begin(), dd.token_begin.end(), lines.begin);
                const auto d1 = std::upper_bound(dd.token_begin.begin(), dd.token_begin.end(), lines.end);
                std::set_intersection(t0, t1, d0, d1, std::back_inserter(common));
                common.erase(std::unique(common.begin(), common.end()), common.end());
            }
            std::vector<size_t> proposed;
            for (const auto & lift : lifts) {
                if (lift.first.begin > c.db && lift.first.begin < c.de) {
                    proposed.push_back(dd.token_begin[(size_t) lift.first.begin]);
                }
            }
            pu::Region region;
            std::string why;
            if (!pu::layout_region(lines, common, proposed, region.layout, why)) {
                verbatim_because("layout");
                continue;
            }
            const int units = region.layout.units();
            std::vector<int> cut_t;
            std::vector<int> cut_d;
            for (size_t cut : region.layout.cuts) {
                cut_t.push_back(token_at(td, cut));
                cut_d.push_back(token_at(dd, cut));
            }
            if (std::count(cut_t.begin(), cut_t.end(), -1) || std::count(cut_d.begin(), cut_d.end(), -1)) {
                verbatim_because("unmapped_cut");
                continue;
            }
            std::vector<int> cost((size_t) units);
            std::vector<double> score((size_t) units);
            region.mandatory.assign((size_t) units, 0);
            int droppable = 0;
            for (int u = 0; u < units; ++u) {
                region.unit_tb.push_back(cut_t[(size_t) u]);
                region.unit_te.push_back(cut_t[(size_t) u + 1]);
                region.unit_db.push_back(cut_d[(size_t) u]);
                region.unit_de.push_back(cut_d[(size_t) u + 1]);
                cost[(size_t) u] = cut_t[(size_t) u + 1] - cut_t[(size_t) u];
                score[(size_t) u] = unit_score(cut_d[(size_t) u], cut_d[(size_t) u + 1]);
                region.mandatory[(size_t) u] =
                    pinned(cut_d[(size_t) u], cut_d[(size_t) u + 1]) ||
                    probe_pinned(cut_d[(size_t) u], cut_d[(size_t) u + 1]) ? 1 : 0;
                if (!region.mandatory[(size_t) u]) droppable += cost[(size_t) u];
            }
            if (droppable <= 0) {
                verbatim_because("all_pinned");
                continue;
            }
            const int unwidened = base_cap(droppable);
            const int cap = widened_cap(unwidened, droppable);
            std::map<std::pair<int, int>, int> marker_costs;
            const auto marker_line = [&] (int first, int last_unit) {
                return pu::inserted_line(text, lines, region.layout.cuts[(size_t) first],
                                         region.layout.cuts[(size_t) last_unit + 1],
                                         pu::marker_text(region.layout.line_count(first, last_unit)));
            };
            const auto marker_cost = [&] (int first, int last_unit) {
                const auto key = std::make_pair(first, last_unit);
                const auto it = marker_costs.find(key);
                if (it != marker_costs.end()) return it->second;
                const int tokens = encode_len(marker_line(first, last_unit));
                marker_costs.emplace(key, tokens);
                return tokens;
            };
            const int total_lines = (int) lines.count();
            const auto preamble_line = [&] (int shown) {
                return pu::inserted_line(text, lines, region.layout.head_end, region.layout.head_end,
                                         pu::preamble_text(c.kind, shown, total_lines));
            };
            int fixed = encode_len(preamble_line(total_lines));
            const auto order = pu::rank_units(score, region.mandatory);
            pu::Admission admitted;
            std::string preamble;
            for (int attempt = 0; attempt < 3; ++attempt) {
                admitted = pu::admit_paging(cost, region.mandatory, order, fixed, cap, marker_cost);
                if (!admitted.ok) break;
                int dropped_lines = 0;
                for (int u = 0; u < units; ++u) {
                    if (!admitted.admitted[(size_t) u]) dropped_lines += region.layout.line_count(u, u);
                }
                preamble = preamble_line(total_lines - dropped_lines);
                const int actual = encode_len(preamble);
                if (admitted.cost - fixed + actual <= cap) {
                    admitted.cost += actual - fixed;
                    break;
                }
                fixed = actual;
                admitted.ok = false;
            }
            if (!admitted.ok) {
                verbatim_because("cap_below_overhead");
                continue;
            }
            if (std::find(admitted.admitted.begin(), admitted.admitted.end(), 0) == admitted.admitted.end()) {
                verbatim_because("nothing_dropped");
                continue;
            }
            const int region_index = region_base + (int) new_regions.size();
            Splice splice;
            splice.begin = cut_t.front();
            splice.end = cut_t.back();
            const auto add = [&] (std::vector<int32_t> tokens, const char * kind) {
                const int at = (int) splice.tokens.size();
                splice.tokens.insert(splice.tokens.end(), tokens.begin(), tokens.end());
                splice.pieces.push_back({at, (int) splice.tokens.size(), kind, region_index, -1});
            };
            add(tokenizer_.encode(preamble), "preamble");
            int kept_tokens = 0;
            for (int u = 0; u < units;) {
                if (admitted.admitted[(size_t) u]) {
                    int b = u;
                    while (b + 1 < units && admitted.admitted[(size_t) b + 1]) ++b;
                    add(std::vector<int32_t>(raw.begin() + cut_t[(size_t) u], raw.begin() + cut_t[(size_t) b + 1]),
                        "paged_text");
                    kept_tokens += cut_t[(size_t) b + 1] - cut_t[(size_t) u];
                    u = b + 1;
                    continue;
                }
                int b = u;
                while (b + 1 < units && !admitted.admitted[(size_t) b + 1]) ++b;
                add(tokenizer_.encode(marker_line(u, b)), "marker");
                u = b + 1;
            }
            region.kind = c.kind;
            region.brief = c.brief;
            region.tool_call_id = c.call_id;
            region.content_sha = pu::sha1_hex(text.substr(c.cb, c.ce - c.cb));
            region.cb = c.cb;
            region.ce = c.ce;
            region.tb = c.tb;
            region.te = c.te;
            region.db = c.db;
            region.de = c.de;
            region.lines = lines;
            region.hashes = pu::line_hashes(text, lines);
            region.kept = admitted.admitted;
            region.held = admitted.admitted;
            region.reread.assign(lines.count(), 0);
            region.cap = unwidened;
            region.droppable = droppable;
            if (pflash_recall_trace_units_) {
                std::vector<long> cuts;
                for (size_t cut : region.layout.cuts) cuts.push_back((long) cut - (long) region.cb);
                admission[k]["trace_units"] = {{"cb", region.cb}, {"content_bytes", region.ce - region.cb},
                                               {"cuts", cuts}, {"kept", region.kept}};
            }
            admission[k]["units"] = units;
            admission[k]["kept_units"] = (int) std::count(admitted.admitted.begin(), admitted.admitted.end(), 1);
            admission[k]["mandatory_units"] =
                (int) std::count(region.mandatory.begin(), region.mandatory.end(), 1);
            admission[k]["cap"] = cap;
            admission[k]["unwidened_cap"] = unwidened;
            admission[k]["optional_served"] = admitted.cost;
            admission[k]["region_tokens"] = splice.end - splice.begin;
            admission[k]["served_tokens"] = splice.tokens.size();
            admission[k]["kept_tokens"] = kept_tokens;
            admission[k]["lines"] = total_lines;
            admission[k]["escaped_lines"] = lines.escaped;
            admission[k]["region"] = region_index;
            count(c.kind == pu::RegionKind::ToolOutput ? "region.tool_output" : "region.user_content");
            new_regions.push_back(std::move(region));
            splices.push_back(std::move(splice));
        }

        // Re-reads: a newest message served verbatim (rejected above, or fallen back while paging) that repeats lines of
        // an earlier region covers them; a unit whose informative lines are all covered is held (never recalled).
        int covered_units = 0;
        for (size_t k : verbatim) {
            Candidate & c = newest[k];
            if (!c.located || c.ce <= c.cb || held_regions.empty()) continue;
            const auto hashes = pu::line_hashes(text, candidate_lines(c));
            for (auto & region : held_regions) {
                const auto match = pu::match_reread(hashes, region.hashes);
                if (match.matched_candidate == 0) continue;
                for (size_t line = 0; line < region.reread.size(); ++line) {
                    if (match.region_covered[line]) region.reread[line] = 1;
                }
                for (int u = 0; u < region.layout.units(); ++u) {
                    if (region.held[(size_t) u]) continue;
                    if (pu::lines_covered(region.reread, match.region_informative, region.layout.first_line(u),
                                          region.layout.cut_line[(size_t) u + 1])) {
                        region.held[(size_t) u] = 1;
                        ++covered_units;
                    }
                }
            }
        }

        // Recall: each earlier region's unheld units, best first, under the region's cap, appended as
        // labelled excerpts at the start of the question; nothing served before is touched.
        json recall_stats = nullptr;
        json gate_stats = nullptr;
        bool recall_fired = false;
        if (recall && scored) {
            Splice block;
            block.begin = block.end = recall_at;
            const std::string open = pu::recall_open();
            const std::string close = pu::recall_close();
            const int wrapper = encode_len(open) + encode_len(close);
            size_t largest = 0;
            for (size_t ri = 1; ri < held_regions.size(); ++ri) {
                if (held_regions[ri].cap > held_regions[largest].cap) largest = ri;
            }
            // Each region's candidates: unheld units, their scores, costs and the region's cap.
            const size_t region_count = held_regions.size();
            std::vector<pu::RecallRegion> candidates(region_count);
            std::vector<std::vector<int>> orders(region_count);
            std::vector<int> region_caps(region_count);
            for (size_t ri = 0; ri < region_count; ++ri) {
                pu::Region & region = held_regions[ri];
                pu::RecallRegion & rc = candidates[ri];
                const int units = region.layout.units();
                rc.score.assign((size_t) units, 0.0);
                rc.unit_cost.assign((size_t) units, 0);
                rc.held = region.held;
                for (int u = 0; u < units; ++u) {
                    rc.score[(size_t) u] = unit_score(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                    if (region.held[(size_t) u]) continue;
                    if (region.lines.escaped) {
                        const size_t from = region.layout.cuts[(size_t) u];
                        const size_t to = region.layout.cuts[(size_t) u + 1];
                        rc.unit_cost[(size_t) u] = encode_len(pu::json_unescape(text, from, to));
                    } else {
                        rc.unit_cost[(size_t) u] = region.unit_te[(size_t) u] - region.unit_tb[(size_t) u];
                    }
                }
                rc.label_cost = encode_len(pu::recall_label_text(region.kind, region.brief) + "\n") + encode_len("\n");
                region_caps[ri] = widened_cap(region.cap, region.droppable);
                rc.cap = region_caps[ri] - (ri == largest ? wrapper : 0);
                orders[ri] = pu::rank_units(rc.score, rc.held);
            }
            std::vector<pu::Admission> planned(region_count);
            const auto nothing = [&] {
                for (size_t ri = 0; ri < region_count; ++ri) {
                    planned[ri].ok = true;
                    planned[ri].admitted.assign((size_t) held_regions[ri].layout.units(), 0);
                }
            };
            // The head's mass on a span: its candidates' lift x overlap / input (the lifts are mass per token
            // relative to uniform, pflash_compress.cpp), pinned candidates excluded so that D <= S. S: every
            // candidate that is not pinned, less what this request's new regions dropped (that content is
            // neither present nor recallable here, and counting it would dilute the deficit of the older
            // regions). A non-finite lift anywhere leaves S non-finite: unscorable, never a silent zero.
            double context = 0.0;
            double new_dropped = 0.0;
            if (pflash_recall_gate_ > 0.0 || pflash_recall_trace_units_) {
                const auto mass_of = [&] (int begin, int end) {
                    double mass = 0.0;
                    for (const auto & lift : lifts) {
                        if (pinned(lift.first.begin, lift.first.end)) continue;
                        const int lo = (std::max)(begin, lift.first.begin);
                        const int hi = (std::min)(end, lift.first.end);
                        if (hi > lo) mass += lift.second * (double) (hi - lo);
                    }
                    return mass / (double) (std::max)(1, input);
                };
                for (const auto & lift : lifts) {
                    if (pinned(lift.first.begin, lift.first.end)) continue;
                    context += lift.second * (double) (lift.first.end - lift.first.begin) / (double) (std::max)(1, input);
                }
                for (const auto & region : new_regions) {
                    for (int u = 0; u < region.layout.units(); ++u) {
                        if (!region.held[(size_t) u]) {
                            new_dropped += mass_of(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                        }
                    }
                }
                for (size_t ri = 0; ri < region_count; ++ri) {
                    const pu::Region & region = held_regions[ri];
                    auto & mass = candidates[ri].mass;
                    mass.assign((size_t) region.layout.units(), 0.0);
                    for (int u = 0; u < region.layout.units(); ++u) {
                        if (!region.held[(size_t) u] || pflash_recall_trace_units_) {
                            mass[(size_t) u] = mass_of(region.unit_db[(size_t) u], region.unit_de[(size_t) u]);
                        }
                    }
                }
            }
            if (pflash_recall_trace_units_) {
                json regions_trace = json::array();
                for (size_t ri = 0; ri < region_count; ++ri) {
                    const pu::Region & region = held_regions[ri];
                    std::vector<int> cost((size_t) region.layout.units());
                    for (int u = 0; u < region.layout.units(); ++u) {
                        cost[(size_t) u] = region.lines.escaped
                            ? encode_len(pu::json_unescape(text, region.layout.cuts[(size_t) u],
                                                           region.layout.cuts[(size_t) u + 1]))
                            : region.unit_te[(size_t) u] - region.unit_tb[(size_t) u];
                    }
                    regions_trace.push_back({{"region", ri}, {"cb", region.cb}, {"held", region.held},
                                             {"mass", candidates[ri].mass}, {"cost", cost},
                                             {"score", candidates[ri].score}, {"cap", candidates[ri].cap},
                                             {"label_cost", candidates[ri].label_cost}});
                }
                stats["recall_units"] = {{"context_mass", context}, {"new_dropped_mass", new_dropped},
                                         {"input", input}, {"regions", regions_trace}};
            }
            const double gate_context = context - new_dropped;
            if (pflash_recall_gate_ > 0.0) {
                if (!(gate_context > 0.0) || !std::isfinite(gate_context)) {
                    count("recall.unscorable");
                    gate_stats = {{"decision", "unscorable"}, {"theta", pflash_recall_gate_}};
                    nothing();
                } else {
                    auto gated = pu::admit_recall_gated(candidates, gate_context, pflash_recall_gate_);
                    planned = std::move(gated.regions);
                    count(gated.gated ? "recall.gate_present" : "recall.gate_admitted");
                    gate_stats = {{"decision", gated.gated ? "present" : "admitted"},
                                  {"theta", pflash_recall_gate_}, {"context_mass", gate_context},
                                  {"new_dropped_mass", new_dropped}, {"deficit_before", gated.deficit_before},
                                  {"deficit_planned", gated.deficit_after}};
                }
            } else {
                for (size_t ri = 0; ri < region_count; ++ri) {
                    const int label_cost = candidates[ri].label_cost;
                    planned[ri] = pu::admit_recall(candidates[ri].unit_cost, candidates[ri].held, orders[ri],
                                                   candidates[ri].cap, [&] (int, int) { return label_cost; });
                }
            }
            double final_deficit = 0.0;
            int trimmed_units = 0;
            std::vector<int32_t> excerpts;
            std::vector<pu::Piece> excerpt_pieces;
            bool excerpts_trail = true;   // the last excerpt so far ends with a newline
            recall_stats = json::array();
            for (size_t ri = 0; ri < region_count; ++ri) {
                pu::Region & region = held_regions[ri];
                const int units = region.layout.units();
                const auto run_text = [&] (int first, int last_unit) {
                    const size_t from = region.layout.cuts[(size_t) first];
                    const size_t to = region.layout.cuts[(size_t) last_unit + 1];
                    return region.lines.escaped ? pu::json_unescape(text, from, to) : text.substr(from, to - from);
                };
                const std::string label = pu::recall_label_text(region.kind, region.brief);
                const int region_cap = region_caps[ri];
                const int cap = candidates[ri].cap;
                const auto & order = orders[ri];
                auto admitted = std::move(planned[ri]);
                const int planned_taken = admitted.taken;
                // The excerpts as served; over the cap (a tokenisation join), the lowest-ranked unit goes.
                std::vector<int32_t> tokens;
                std::vector<pu::Piece> pieces;
                bool trail = excerpts_trail;
                const int region_index = (int) ri;
                // Excerpts are separated by one blank line: label line, the run's lines, blank line, next label.
                const auto build = [&] {
                    tokens.clear();
                    pieces.clear();
                    trail = excerpts_trail;
                    bool first = excerpts.empty();
                    const auto add = [&] (std::vector<int32_t> part, const char * kind) {
                        const int at = (int) tokens.size();
                        tokens.insert(tokens.end(), part.begin(), part.end());
                        pieces.push_back({at, (int) tokens.size(), kind, region_index, -1});
                    };
                    for (int u = 0; u < units;) {
                        if (!admitted.admitted[(size_t) u]) {
                            ++u;
                            continue;
                        }
                        int b = u;
                        while (b + 1 < units && admitted.admitted[(size_t) b + 1]) ++b;
                        const std::string body = run_text(u, b);
                        const bool lead = !body.empty() && body.front() == '\n';
                        if (!first) add(tokenizer_.encode(trail ? "\n" : "\n\n"), "recall_wrapper");
                        first = false;
                        add(tokenizer_.encode(label + (lead ? "" : "\n")), "recall_label");
                        if (region.lines.escaped) {
                            add(tokenizer_.encode(body), "recall_text");
                        } else {
                            add(std::vector<int32_t>(raw.begin() + region.unit_tb[(size_t) u],
                                                     raw.begin() + region.unit_te[(size_t) b]),
                                "recall_text");
                        }
                        trail = !body.empty() && body.back() == '\n';
                        u = b + 1;
                    }
                };
                build();
                for (auto it = admitted.taken > 0 ? order.rbegin() : order.rend();
                     (int) tokens.size() > cap && it != order.rend(); ++it) {
                    if (!admitted.admitted[(size_t) *it]) continue;
                    admitted.admitted[(size_t) *it] = 0;
                    --admitted.taken;
                    build();
                }
                int appended_units = 0;
                for (int u = 0; u < units; ++u) {
                    if (!admitted.admitted[(size_t) u]) {
                        // The gate's result as served: what the cap trim removed is still missing.
                        if (!candidates[ri].held[(size_t) u] && (size_t) u < candidates[ri].mass.size()) {
                            final_deficit += candidates[ri].mass[(size_t) u];
                        }
                        continue;
                    }
                    region.held[(size_t) u] = 1;
                    ++appended_units;
                }
                trimmed_units += planned_taken - admitted.taken;
                region.recalled_tokens += (int) tokens.size();
                if (!tokens.empty()) excerpts_trail = trail;
                for (auto piece : pieces) {
                    piece.begin += (int) excerpts.size();
                    piece.end += (int) excerpts.size();
                    excerpt_pieces.push_back(piece);
                }
                excerpts.insert(excerpts.end(), tokens.begin(), tokens.end());
                recall_stats.push_back({{"region", region_index}, {"units", appended_units},
                                        {"tokens", tokens.size()}, {"cap", region_cap},
                                        {"wrapper", ri == largest ? wrapper : 0},
                                        {"cumulative_tokens", region.recalled_tokens}});
            }
            if (gate_stats.is_object() && gate_stats.contains("deficit_planned")) {
                gate_stats["deficit_after"] = final_deficit / gate_context;
                gate_stats["trimmed_units"] = trimmed_units;
            }
            if (excerpts.empty()) {
                count("recall.empty");
            } else {
                recall_fired = true;
                count("recall.fired");
                const auto open_tokens = tokenizer_.encode(open);
                block.tokens = open_tokens;
                block.pieces.push_back({0, (int) open_tokens.size(), "recall_wrapper", -1, -1});
                for (auto piece : excerpt_pieces) {
                    piece.begin += (int) open_tokens.size();
                    piece.end += (int) open_tokens.size();
                    block.pieces.push_back(piece);
                }
                block.tokens.insert(block.tokens.end(), excerpts.begin(), excerpts.end());
                const int close_at = (int) block.tokens.size();
                const auto close_tokens = tokenizer_.encode(close);
                block.tokens.insert(block.tokens.end(), close_tokens.begin(), close_tokens.end());
                block.pieces.push_back({close_at, (int) block.tokens.size(), "recall_wrapper", -1, -1});
                splices.insert(splices.begin(), std::move(block));
            }
        }

        // The served prompt = the view's served prefix, then the raw prompt from where the view ended with
        // every splice applied (raw target slices between them).
        std::stable_sort(splices.begin(), splices.end(),
                         [] (const Splice & a, const Splice & b) { return a.begin < b.begin; });
        std::vector<int32_t> served;
        std::vector<pu::Piece> pieces;
        const int turn_index = (continues ? view.turns : 0) + 1;
        int position = 0;
        if (continues) {
            served.assign(view.view_tokens.begin(), view.view_tokens.begin() + view.view_gen_begin);
            for (auto piece : view.pieces) {
                if (piece.begin >= view.view_gen_begin) continue;
                piece.end = (std::min)(piece.end, view.view_gen_begin);
                pieces.push_back(piece);
            }
            position = view.raw_gen_begin;
        }
        const auto add_raw = [&] (int from, int to, const char * kind) {
            if (to <= from) return;
            const int at = (int) served.size();
            served.insert(served.end(), raw.begin() + from, raw.begin() + to);
            pieces.push_back({at, (int) served.size(), kind, -1, turn_index});
        };
        bool ordered = true;
        for (auto & splice : splices) {
            if (splice.begin < position || splice.end > raw_gen_begin) {
                ordered = false;
                break;
            }
            add_raw(position, splice.begin, "raw");
            const int at = (int) served.size();
            served.insert(served.end(), splice.tokens.begin(), splice.tokens.end());
            for (auto piece : splice.pieces) {
                piece.begin += at;
                piece.end += at;
                piece.turn = turn_index;
                pieces.push_back(piece);
            }
            position = splice.end;
        }
        if (!ordered) return serve_raw("splice_order");
        add_raw(position, raw_gen_begin, "raw");
        add_raw(raw_gen_begin, prompt_tokens, "generation");

        if (continues && config_.max_ctx > 0 && (int) served.size() + req.max_output > config_.max_ctx) {
            // A view that cannot continue is reset to admission on the raw prompt.
            count("reset.context");
            stats["reset"] = "context";
            stats.erase("recall_gate");
            stats.erase("recall_units");
            continue;
        }
        // A turn served raw instead of continuing a stored view leaves a raw view (no regions), so its
        // descendants continue what it served rather than the view it replaced. Not when the raw prompt does
        // not fit either: a retry with a smaller output allowance may still continue that view.
        const bool raw_fits = config_.max_ctx <= 0 || prompt_tokens + req.max_output <= config_.max_ctx;
        if (!continues && new_regions.empty() && !(found_view && raw_fits)) {
            stats["admission"] = admission;
            return serve_raw(region_candidates.empty() ? "no_region" : "no_region_paged");
        }

        pu::View next;
        next.lineage = continues ? view.lineage : ++pflash_unified_lineage_;
        next.version = continues ? view.version + 1 : 1;
        next.config = pflash_unified_config_;
        next.raw_tokens = raw;
        next.raw_gen_begin = raw_gen_begin;
        next.drafter_ids = drafter_ids;
        next.drafter_gen_begin = turn.generation_begin;
        next.view_tokens = served;
        next.view_gen_begin = (int) (served.size() - generation.size());
        next.regions = std::move(held_regions);
        for (auto & region : new_regions) next.regions.push_back(std::move(region));
        next.pieces = pieces;
        next.turns = turn_index;

        const char * decision = !new_regions.empty() ? (recall_fired ? "region_recall" : "region")
                              : recall_fired ? "recall" : continues ? "continue" : "raw";
        if (std::strcmp(decision, "raw") == 0) {
            count("raw.reset");
            stats["reason"] = "reset";
        } else {
            count(std::string("serve.") + decision);
        }
        stats["decision"] = decision;
        stats["turn"] = turn_index;
        stats["lineage"] = next.lineage;
        stats["continued"] = continues;
        stats["reused_tokens"] = continues ? view.view_gen_begin : 0;
        stats["served_tokens"] = served.size();
        stats["over_raw"] = (int) served.size() - prompt_tokens;
        stats["admission"] = admission;
        stats["regions"] = next.regions.size();
        stats["reread_held_units"] = covered_units;
        if (!recall_stats.is_null()) stats["recall"] = recall_stats;
        if (!gate_stats.is_null()) stats["recall_gate"] = gate_stats;
        if (recall && !scored) stats["recall"] = "unscored";
        json piece_list = json::array();
        for (const auto & piece : pieces) {
            piece_list.push_back({piece.begin, piece.end, piece.kind, piece.region, piece.turn});
        }
        stats["pieces"] = std::move(piece_list);

        prepared.tokens = served;
        prepared.compressed = served != raw;
        prepared.unified_view = true;
        prepared.snapshot_cut = next.view_gen_begin;
        prepared.pflash_stats = {
            {"unified", stats},
            {"compress_ms", std::round(compress_ms * 10.0) / 10.0},
            {"drafter_input_tokens", input},
            {"compressed_tokens", served.size()},
            {"drafter_fingerprint_fnv1a64", http_detail::pflash_token_fingerprint(drafter_ids)},
        };
        if (scored || !result.candidate_lifts.empty() || result.ok) {
            prepared.pflash_stats["scorer_resume"] = result.scorer_resume;
            prepared.pflash_stats["scorer_new_tokens"] = result.scorer_new_tokens;
            prepared.pflash_stats["scorer_forward_ms"] = std::round(result.scorer_forward_s * 10000.0) / 10.0;
            if (result.spread_valid) prepared.pflash_stats["spread"] = {{"spread", result.spread},
                                                                         {"spread_k", result.spread_k}};
            if (result.budget_widened) prepared.pflash_stats["stage2"] = {{"widened", true}};
        }
        std::fprintf(stderr,
            "[pflash-unified] %s turn=%d served=%zu raw=%d reused=%d regions=+%zu/%zu recall=%s%s%s\n",
            decision, turn_index, served.size(), prompt_tokens, continues ? view.view_gen_begin : 0,
            new_regions.size(), next.regions.size(),
            recall_fired ? "fired" : (recall_stats.is_array() ? "empty" : (recall ? "unscored" : "no")),
            disk_cache_.disabled() ? "" : " cached_source=",
            disk_cache_.disabled() ? "" : restorable_prefix.source);
        std::fflush(stderr);
        // A view the RAM store evicts goes to disk (with the disk session cache on), as an evicted KV snapshot does.
        for (const auto & evicted : pflash_unified_views_.remember(std::move(next))) {
            if (pflash_unified_disk_views_.enabled()) pflash_unified_disk_views_.save(evicted);
        }
        if (prepared.compressed) trace_pflash_served(req, prepared);
        return {};
    }
    return serve_raw("reset_failed");
}

HttpServer::PreparedPrompt HttpServer::prepare_prompt(
        const ParsedRequest & req) {
    PreparedPrompt prepared;
    prepared.tokens = req.prompt_tokens;
    if (req.images) {
        if (!config_.image_input_enabled || !req.images->matches(prepared.tokens)) {
            prepared.error_status = 400;
            prepared.error = "image request binding or serving mode is invalid";
        } else {
            prepared.images = req.images;
        }
        return prepared;
    }

    if (config_.pflash_mode != ServerConfig::PflashMode::OFF &&
        drafter_tokenizer_ != nullptr) {
        const int prompt_tokens = (int) req.prompt_tokens.size();
        bool should_compress =
            config_.pflash_mode == ServerConfig::PflashMode::ALWAYS ||
            (config_.pflash_mode == ServerConfig::PflashMode::AUTO &&
             prompt_tokens >= config_.pflash_threshold);
        const bool continuation = should_compress &&
            is_continuation_request(req.messages);
        const bool selection_environment =
            luce::pflash::has_pflash_selection_environment();
        // With a strict-selection environment PFlash owns every turn —
        // multi-turn chit-chat compresses the whole rendered history plus
        // the current user turn instead of routing to FlowKV. Only the
        // per-request FlowKV disk-compression mode still conflicts.
        const bool selection_owns_compression =
            should_compress && selection_environment;
        if (selection_owns_compression) {
            luce::pflash::PFlashSelectionConfig experiment;
            std::string experiment_error;
            if (!luce::pflash::resolve_pflash_selection(
                    0, 32, experiment, experiment_error)) {
                prepared.error_status = 500;
                prepared.error = "invalid PFlash strict selection config: " +
                    experiment_error;
                return prepared;
            }
            if (req.disk_cache_policy.compress) {
                prepared.error_status = 500;
                prepared.error =
                    "PFlash strict selection does not support FlowKV compression";
                return prepared;
            }
        }

        if (should_compress && continuation && req.messages.is_array() &&
            !selection_owns_compression) {
            // FlowKV owns continuation compression automatically. Falling
            // back to whole-prompt compression would destroy the reusable
            // system/tool prefix anchor, and requiring a separate disk-cache
            // flag made --prefill-compression auto silently do nothing.
            apply_flowkv_compression(req, prepared);
            should_compress = false;
        } else if (should_compress && continuation &&
                   !selection_owns_compression) {
            should_compress = false;
            std::fprintf(stderr,
                "[pflash] skip-compress (continuation without messages array)\n");
        }

        if (should_compress && req.disk_cache_policy.compress) {
            // Turn one stays verbatim so the next turn can reuse its KV prefix.
            should_compress = false;
            std::fprintf(stderr,
                "[flowkv] turn-1 verbatim (system kept as cache anchor)\n");
        }

        if (should_compress) {
            PreparedPrompt uncompressed = prepared;
            prepared.error = apply_pflash_compression(req, prepared);
            if (!prepared.error.empty()) {
                // Failure policy D5: serve the raw prompt when it is admissible,
                // and record the fallback; PFLASH_FAIL_CLOSED=1 keeps the error.
                // A relevance-spread fallback is a policy decision, not a
                // failure: PFLASH_FAIL_CLOSED does not refuse it.
                const bool spread_fallback = !prepared.pflash_spread_fallback.is_null();
                const bool fail_closed = http_detail::pflash_fail_closed_from_env();
                const auto decision = http_detail::pflash_fallback_decision(
                    prepared.error, fail_closed && !spread_fallback, prompt_tokens,
                    req.max_output, config_.max_ctx);
                const std::string reason = http_detail::pflash_failure_reason(
                    prepared.error, prepared.pflash_failure_detail);
                {
                    std::lock_guard<std::mutex> lk(pflash_failure_mu_);
                    if (decision.fallback) {
                        ++pflash_fallback_served_;
                        ++pflash_fallback_reasons_[reason];
                    } else {
                        ++pflash_fallback_refused_;
                        ++pflash_refused_reasons_[decision.refused];
                    }
                }
                if (!decision.fallback) {
                    if (!fail_closed) {
                        std::fprintf(stderr,
                            "[pflash-fallback] refused=%s reason=%s prompt_tokens=%d "
                            "max_ctx=%d error=%s\n",
                            decision.refused.c_str(), reason.c_str(), prompt_tokens,
                            config_.max_ctx, prepared.error.c_str());
                        std::fflush(stderr);
                    }
                    prepared.error_status = 500;
                    return prepared;
                }
                std::fprintf(stderr,
                    "[pflash-fallback] serving the raw prompt (%d tokens) reason=%s "
                    "error=%s detail=%s\n",
                    prompt_tokens, reason.c_str(), prepared.error.c_str(),
                    prepared.pflash_failure_detail.c_str());
                std::fflush(stderr);
                json record = {
                    {"reason", reason},
                    {"error", prepared.error},
                    {"prompt_tokens", prompt_tokens},
                };
                if (!prepared.pflash_failure_detail.empty()) {
                    record["detail"] = prepared.pflash_failure_detail;
                }
                if (spread_fallback) {
                    for (const auto & [key, value] : prepared.pflash_spread_fallback.items()) {
                        record[key] = value;
                    }
                }
                // A raw fallback replaces the conversation's served prefix.
                // Keeping its previous compressed view would bypass raw-cache
                // admission and revive dropped history on the next turn.
                const size_t forgotten = pflash_views_.forget(req.prompt_tokens);
                if (forgotten > 0) record["views_forgotten"] = forgotten;
                const size_t unified_forgotten = forget_unified_views(req.prompt_tokens);
                if (unified_forgotten > 0) record["unified_lineages_forgotten"] = unified_forgotten;
                const std::string unified_handback = prepared.unified_handback;
                prepared = std::move(uncompressed);
                prepared.unified_handback = unified_handback;
                prepared.pflash_stats = {{"pflash_fallback", std::move(record)}};
            }
        }
    }

    // PFLASH_VIEW_TRACE_PATH: every request leaves one record, the
    // uncompressed ones too (kind "raw"), so a reader never has to infer
    // what was served from the absence of a line.
    if (!prepared.compressed && prepared.error.empty()) trace_pflash_served(req, prepared);

    const int prompt_length = prepared.full_cache_served_tokens >= 0
        ? prepared.full_cache_served_tokens
        : (int) prepared.tokens.size();
    if (effective_prompt_overflows(
            (int) prepared.tokens.size(), prepared.full_cache_served_tokens,
            req.max_output, config_.max_ctx)) {
        prepared.error_status = 400;
        prepared.error = context_overflow_message(
            config_.max_ctx, prompt_length, req.max_output);
    }
    // A request the chat view serves after a hand-back ends the conversation's unified views; one refused keeps
    // them, so a retry can still continue its view.
    if (prepared.error.empty() && !prepared.unified_handback.empty()) forget_unified_views(req.prompt_tokens);
    return prepared;
}


} // namespace luce::common
