#include "response_writer.h"
#include "http_server.h"
#include "completion_status.h"
#include "response_error.h"

namespace luce::common::response_writer {

// Classifies one generated token for delivery to the SseEmitter, filling
// `text` with the deliverable form for kThinkTag / kText. Shared by the
// streaming on_token callback and the non-streaming replay: the two paths
// MUST classify identically, or the reasoning/content split diverges
// between streamed and non-streamed responses.
TokenDelivery classify_generated_token(
        Tokenizer & tokenizer, SseEmitter & emitter,
        int32_t token, std::string & text) {
    if (token == tokenizer.eos_id() || token == tokenizer.eos_chat_id()) {
        return TokenDelivery::kSkip;
    }

    const std::string & raw = tokenizer.raw_token(token);
    if (emitter.suppress_undeclared_tool_protocol_token(raw)) {
        return TokenDelivery::kSkip;
    }

    // Gemma4 thinking channel (<|channel> / <channel|>) and Qwen3.6
    // thinking markers share one mapped dialect. The Qwen markers
    // <think> (id 248068) and </think> (id 248069) are SINGLE special
    // tokens in the added_tokens vocab: without this mapping they would
    // hit the generic "<...>" strip below and be silently dropped, the
    // emitter would never see the reasoning→content transition, and the
    // whole answer would land in reasoning_content with empty content.
    if (raw == "<|channel>" || raw == "<think>") {
        text = "<think>";
        return TokenDelivery::kThinkTag;
    }
    if (raw == "<channel|>" || raw == "</think>") {
        text = "</think>\n";
        return TokenDelivery::kThinkTag;
    }

    // Bailing V3 stores its tool-call XML delimiters as added special
    // tokens. They are part of the model's public output protocol, not chat
    // control markers: keep them so the shared parser can reconstruct an
    // OpenAI `tool_calls` object. Stripping them leaves only three unrelated
    // text lines (function name, argument name, value).
    if (raw == "<tool_call>" || raw == "</tool_call>" ||
        raw == "<arg_key>" || raw == "</arg_key>" ||
        raw == "<arg_value>" || raw == "</arg_value>") {
        text = raw;
        return TokenDelivery::kText;
    }

    // Other special tokens are internal control markers. Byte-fallback
    // tokens such as <0xAB> are text and must still reach the emitter.
    if (raw.size() >= 2 && raw[0] == '<' && raw[1] == '|') {
        return TokenDelivery::kSkip;
    }
    if (raw.size() >= 2 && raw[0] == '<' && raw.back() == '>' &&
        !(raw.size() == 6 && raw[1] == '0' && raw[2] == 'x')) {
        return TokenDelivery::kSkip;
    }

    text = tokenizer.token_text(token);
    return TokenDelivery::kText;
}

CompletionTokenCounts finish_token_delivery(const GenerateResult &result, Tokenizer &tokenizer,
                                           SseEmitter &emitter, int generation_cap) {
    CompletionTokenCounts counts;
    counts.total = static_cast<int>(result.tokens.size());
    const bool is_eos = !result.tokens.empty() &&
        (result.tokens.back() == tokenizer.eos_id() || result.tokens.back() == tokenizer.eos_chat_id());
    emitter.emit_finish(counts.total, nullptr, generation_cap, is_eos);

    // Split reasoning vs content at the emitter's REASONING→CONTENT
    // transition; see first_content_token_index() in sse_emitter.h.
    // Skipped specials mean `emitted` can be below counts.total — the
    // remainder is unattributed (e.g. TOOL_BUFFER).
    const int first_content = emitter.first_content_token_index();
    const int emitted = emitter.emit_token_count();
    counts.reasoning = first_content < 0 ? emitted : first_content;
    counts.content = first_content < 0 ? 0 : emitted - first_content;
    return counts;
}

json build_openai_completion_response(
        const ParsedRequest & req, const GenerateResult & result,
        int generation_cap, const GenTimings & timings,
        const CompletionTokenCounts & counts, const SseEmitter & emitter,
        const Tokenizer * tokenizer) {
    json message = {
        {"role", "assistant"},
        {"content", emitter.accumulated_text()},
    };
    if (!emitter.reasoning_text().empty()) {
        // Multi-dialect reasoning emission — same text, three keys. See
        // docs/specs/thinking-budget.md "Response shape — multi-dialect
        // aliasing".
        //   reasoning_content : DeepSeek R1 / dflash primary
        //   reasoning         : OpenRouter / Anthropic-gateway flat
        //   reasoning_details : typed-block list; single block.
        const std::string & reasoning = emitter.reasoning_text();
        message["reasoning_content"] = reasoning;
        message["reasoning"] = reasoning;
        message["reasoning_details"] = json::array({
            {{"type", "reasoning.text"}, {"text", reasoning}},
        });
    }
    if (!emitter.tool_calls().empty()) {
        json tool_calls = json::array();
        for (const auto & tool_call : emitter.tool_calls()) {
            tool_calls.push_back({
                {"id", tool_call.id},
                {"type", "function"},
                {"function", {
                    {"name", tool_call.name},
                    {"arguments", tool_call.arguments},
                }},
            });
        }
        message["tool_calls"] = tool_calls;
    }
    // The emitter only knows "stop" / "tool_calls"; it cannot see that the
    // daemon hit the n_gen cap. Derive "length" from the committed-token
    // count — OpenAI-compatible clients (open-webui, Cline) gate retry
    // logic on finish_reason == "length".
    const bool is_eos = tokenizer && !result.tokens.empty() &&
        (result.tokens.back() == tokenizer->eos_id() ||
         result.tokens.back() == tokenizer->eos_chat_id());
    std::string finish_reason = emitter.finish_reason();
    if (finish_reason == "stop" && !is_eos && !emitter.stop_hit() && counts.total >= generation_cap) {
        finish_reason = "length";
    }
    // Degenerate decode (post-close repetition-loop watchdog) also reports
    // "length": OpenAI/Anthropic/Gemini all collapse budget-class events
    // into one closed enum, with richer signal in sidecar fields below.
    if (result.degenerate_decode_close) finish_reason = "length";

    json choice = {
        {"index", 0},
        {"message", message},
        {"finish_reason", finish_reason},
    };
    if (req.thinking_opt_in) {
        // finish_details mirrors ds4_eval.c's eval_think_close_info.
        // close_kind is "natural" when the model closed its own thinking
        // block, "hard" when the BudgetHook force-closed it at the budget
        // boundary. See docs/specs/thinking-budget.md "v2 design".
        choice["finish_details"] = {
            {"close_kind", result.budget_forced_close ? "hard" : "natural"},
            {"thinking_tokens", counts.reasoning},
            {"content_tokens", counts.content},
            {"total_tokens", counts.total},
        };
        // Honest signaling: the answer after an aborted repetition loop is
        // unreliable; surface that without breaking the finish_reason enum.
        if (result.degenerate_decode_close) {
            choice["finish_details"]["degenerate_decode"] = true;
        }
    }

    // usage.completion_tokens_details.reasoning_tokens — OpenAI o1/o3
    // standard location; kept in sync with finish_details.thinking_tokens.
    // usage.timings — per-request prefill/decode wall clock, additive to
    // the OpenAI shape (ignored by clients that don't recognize it).
    // spec_decode_ran disambiguates a real zero-acceptance speculative run
    // from an autoregressive fallback. See docs/specs/thinking-budget.md §6.3.
    const int prompt_tokens = usage_prompt_tokens(req);
    const json usage = {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", counts.total},
        {"total_tokens", prompt_tokens + counts.total},
        {"completion_tokens_details", {
            {"reasoning_tokens", counts.reasoning},
        }},
        {"prompt_tokens_details", {
            {"cached_tokens", timings.cached_prefix_tokens},
        }},
        {"timings", build_timings_json(timings, counts.total)},
        {"accept_rate", result.accept_rate},
        {"spec_decode_ran", result.spec_decode_ran},
    };
    return {
        {"id", req.response_id},
        {"object", "chat.completion"},
        {"created", std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count()},
        {"model", req.model},
        {"choices", json::array({choice})},
        {"usage", usage},
    };
}

json build_anthropic_response(
        const ParsedRequest & req, const GenerateResult & result,
        int generation_cap, const GenTimings & timings,
        const CompletionTokenCounts & counts, const SseEmitter & emitter,
        const Tokenizer * tokenizer) {
    json content = json::array();
    if (!emitter.reasoning_text().empty()) {
        content.push_back({
            {"type", "thinking"},
            {"thinking", emitter.reasoning_text()},
        });
    }
    // Tool-only replies intentionally omit an empty text block; Anthropic
    // clients expect the tool_use blocks to stand alone.
    if (!emitter.accumulated_text().empty()) {
        content.push_back({
            {"type", "text"},
            {"text", emitter.accumulated_text()},
        });
    }
    for (const auto & tool_call : emitter.tool_calls()) {
        json input = json::object();
        if (!tool_call.arguments.empty()) {
            json parsed = json::parse(tool_call.arguments, nullptr, false);
            if (!parsed.is_discarded() && parsed.is_object()) {
                input = std::move(parsed);
            } else {
                input = {{"_raw", tool_call.arguments}};
            }
        }
        content.push_back({
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name},
            {"input", std::move(input)},
        });
    }

    // stop_reason is Anthropic's analog of finish_reason, with the same
    // length-vs-EOS distinction — Cline / Anthropic SDK clients gate
    // retry logic on stop_reason == "max_tokens".
    const bool is_eos = tokenizer && !result.tokens.empty() &&
        (result.tokens.back() == tokenizer->eos_id() ||
         result.tokens.back() == tokenizer->eos_chat_id());
    std::string stop_reason;
    if (emitter.finish_reason() == "tool_calls") {
        stop_reason = "tool_use";
    } else if (!is_eos && counts.total >= generation_cap) {
        stop_reason = "max_tokens";
    } else {
        stop_reason = "end_turn";
    }

    const json usage = {
        {"input_tokens", usage_prompt_tokens(req)},
        {"output_tokens", counts.total},
        {"timings", build_timings_json(timings, counts.total)},
        {"accept_rate", result.accept_rate},
        {"spec_decode_ran", result.spec_decode_ran},
    };
    return {
        {"id", req.response_id},
        {"type", "message"},
        {"role", "assistant"},
        {"model", req.model},
        {"content", content},
        {"stop_reason", stop_reason},
        {"usage", usage},
    };
}

json build_responses_api_response(
        const ParsedRequest & req, const GenerateResult & result,
        int generation_cap, const GenTimings & timings, const CompletionTokenCounts & counts,
        const SseEmitter & emitter, const Tokenizer *tokenizer) {
    // The same items as the stream's response.completed: the assistant
    // message first, then one function_call item per call.
    const bool is_eos = tokenizer && !result.tokens.empty() &&
        (result.tokens.back() == tokenizer->eos_id() || result.tokens.back() == tokenizer->eos_chat_id());
    const bool incomplete = completion_is_truncated(emitter.finish_reason(), counts.total,
        generation_cap, is_eos, emitter.stop_hit(), result.degenerate_decode_close);
    json output = responses_output_items(
        req.response_id + "_msg", emitter.accumulated_text(), emitter.tool_calls(),
        emitter.reasoning_text());

    if (incomplete) output[0]["status"] = "incomplete";
    const int prompt_tokens = usage_prompt_tokens(req);
    const json usage = {
        {"input_tokens", prompt_tokens},
        {"output_tokens", counts.total},
        {"total_tokens", prompt_tokens + counts.total},
        {"input_tokens_details", {
            {"cached_tokens", timings.cached_prefix_tokens},
        }},
        {"timings", build_timings_json(timings, counts.total)},
        {"accept_rate", result.accept_rate},
        {"spec_decode_ran", result.spec_decode_ran},
    };
    json response = {
        {"id", req.response_id},
        {"object", "response"},
        {"status", incomplete ? "incomplete" : "completed"},
        {"model", req.model},
        {"output", output},
        {"usage", usage},
    };
    if (incomplete) response["incomplete_details"] = {{"reason", "max_output_tokens"}};
    return response;
}

json build_non_streaming_response(
        const ParsedRequest & req, const GenerateResult & result,
        int generation_cap, const GenTimings & timings,
        const CompletionTokenCounts & counts, SseEmitter & emitter,
        const Tokenizer * tokenizer) {
    if (emitter.error()) {
        return build_error_response(req.format, *emitter.error(), req.response_id);
    }
    switch (req.format) {
    case ApiFormat::OPENAI_CHAT:
        return build_openai_completion_response(
            req, result, generation_cap, timings, counts, emitter, tokenizer);
    case ApiFormat::ANTHROPIC:
        return build_anthropic_response(
            req, result, generation_cap, timings, counts, emitter, tokenizer);
    case ApiFormat::RESPONSES:
        return build_responses_api_response(
            req, result, generation_cap, timings, counts, emitter, tokenizer);
    default:
        return {{"text", emitter.accumulated_text()}};
    }
}

json build_non_streaming_response(
        const ParsedRequest & req, const GenerateResult & result,
        int generation_cap, const GenTimings & timings, Tokenizer & tokenizer,
        SseEmitter & emitter) {
    const CompletionTokenCounts counts = finish_token_delivery(result, tokenizer, emitter, generation_cap);
    return build_non_streaming_response(
        req, result, generation_cap, timings, counts, emitter, &tokenizer);
}


} // namespace luce::common::response_writer
