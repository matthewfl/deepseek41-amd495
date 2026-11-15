#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <string>

namespace luce::common {
struct ParsedRequest;
struct GenerateResult;
struct GenTimings;
class SseEmitter;
class Tokenizer;

// API serialization is shared by the native scheduler and the serial adapter.
// It consumes an emitter's already-delivered token state independently of
// sockets, admission, prefix caches, and engine scheduling.
namespace response_writer {
struct CompletionTokenCounts {
    int total = 0;
    int reasoning = 0;
    int content = 0;
};
enum class TokenDelivery { kSkip, kThinkTag, kText };
TokenDelivery classify_generated_token(Tokenizer &, SseEmitter &, int32_t, std::string &);
nlohmann::json build_non_streaming_response(const ParsedRequest &, const GenerateResult &,
    int generation_cap, const GenTimings &, const CompletionTokenCounts &,
    SseEmitter &, const Tokenizer * = nullptr);
nlohmann::json build_non_streaming_response(const ParsedRequest &, const GenerateResult &,
    int generation_cap, const GenTimings &, Tokenizer &, SseEmitter &);
} // namespace response_writer
} // namespace luce::common
