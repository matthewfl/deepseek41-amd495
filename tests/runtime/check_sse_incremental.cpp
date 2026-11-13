#include "server/sse_emitter.h"
#include <cassert>
#include <map>
#include <iostream>
#include <string>
using namespace luce::common;
namespace {
std::string content(const std::vector<std::string> &frames) {
    std::string result;
    for (const auto &frame : frames) {
        size_t position = 0;
        while ((position = frame.find("data: ", position)) != std::string::npos) {
            position += 6;
            const auto end = frame.find('\n', position);
            const auto text = frame.substr(position, end - position);
            if (text != "[DONE]") {
                const auto event = json::parse(text);
                for (const auto &choice : event.value("choices", json::array())) {
                    const auto delta = choice.value("delta", json::object());
                    result += delta.value("content", "");
                    result += delta.value("reasoning_content", "");
                }
            }
            position = end == std::string::npos ? frame.size() : end;
        }
    }
    return result;
}
SseEmitter emitter(const std::vector<std::string> &stops = {}, bool thinking = false) {
    return SseEmitter(ApiFormat::OPENAI_CHAT, "fixture", "ds41", 8,
                      json::array(), nullptr, stops, thinking);
}
}
int main(int argc, char **argv) {
    // A model-free stream fixture for testing real client parsers as well as
    // the assertions below. No live requests or GPU are required.
    if (argc == 2 && std::string(argv[1]) == "--responses-fixture") {
        SseEmitter stream(ApiFormat::RESPONSES, "fixture", "ds41", 8,
                          json::array(), nullptr, {}, true);
        auto write = [](const auto &frames) { for (const auto &f : frames) std::cout << f; };
        write(stream.emit_start());
        write(stream.emit_token("consider carefully"));
        write(stream.emit_token("</think>answer"));
        write(stream.emit_finish(9));
        return 0;
    }

    // Pi uses Responses reasoning items, not Chat reasoning_content. Verify
    // thinking is visible before finish, and item IDs/indices survive tools.
    for (bool started : {false, true}) {
        SseEmitter stream(ApiFormat::RESPONSES, "reasoning-fixture", "ds41", 8,
                          json::array(), nullptr, {}, started);
        std::vector<std::string> frames = stream.emit_start();
        auto append = [&](const auto &more) { frames.insert(frames.end(), more.begin(), more.end()); };
        append(stream.emit_token(started ? "consider carefully" : "<think>consider carefully"));
        bool live_delta = false;
        for (const auto &f : frames)
            live_delta |= f.find("response.reasoning_summary_text.delta") != std::string::npos;
        assert(live_delta); // regression: previously explicitly discarded
        append(stream.emit_token("</think>answer"));
        append(stream.emit_finish(9));
        std::map<int, json> opened;
        std::string thinking;
        json completed;
        for (const auto &f : frames) {
            const auto begin = f.find("data: ");
            if (begin == std::string::npos) continue;
            const auto e = json::parse(f.substr(begin + 6));
            const auto type = e.value("type", "");
            if (type == "response.output_item.added") {
                const int index = e.at("output_index");
                assert(!opened.count(index));
                opened[index] = e.at("item");
            }
            if (type == "response.reasoning_summary_text.delta") {
                assert(opened.at(e.at("output_index")).at("type") == "reasoning");
                thinking += e.at("delta").get<std::string>();
            }
            if (type == "response.output_item.done") {
                assert(opened.at(e.at("output_index")).at("id") == e.at("item").at("id"));
            }
            if (type == "response.completed") completed = e.at("response");
        }
        assert(thinking == "consider carefully");
        assert(completed.at("output").at(1).at("summary").at(0).at("text") == thinking);
        assert(completed.at("output_text") == "answer");
        ToolCall call; call.id = "call_fixture"; call.name = "edit"; call.arguments = "{}";
        const auto items = responses_output_items("msg", "answer", {call}, thinking);
        assert(items.at(1).at("type") == "reasoning");
        assert(items.at(2).at("type") == "function_call");
    }
    for (auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC, ApiFormat::RESPONSES}) {
        SseEmitter stream(format, "fixture", "ds41", 8, json::array(), nullptr);
        stream.emit_start();
        const auto frames = stream.emit_token("first");
        assert(!frames.empty());
        assert(stream.accumulated_text() == "first");
    }
    {
        auto stream = emitter();
        stream.emit_start();
        // The actual short marker formerly remained entirely buffered until
        // emit_finish. Each safe piece must already produce wire content.
        assert(content(stream.emit_token("ORBIT")) == "ORBIT");
        assert(content(stream.emit_token("_495A")) == "_495A");
    }
    for (bool thinking : {false, true}) {
        auto stream = emitter({}, thinking);
        assert(content(stream.emit_token("hello world")) == "hello world");
        assert(content(stream.emit_token("</thi")).empty());
        assert(content(stream.emit_token("nk>world")) == "world");
    }
    {
        auto stream = emitter();
        assert(content(stream.emit_token("visible<thi")) == "visible");
        assert(content(stream.emit_token("nk>secret</th")) == "secret");
        assert(content(stream.emit_token("ink>answer")) == "answer");
    }
    {
        auto stream = emitter({"STOP"});
        assert(content(stream.emit_token("safe ST")) == "safe ");
        assert(content(stream.emit_token("O")).empty());
        assert(content(stream.emit_token("P forbidden")).empty());
        assert(stream.stop_hit());
    }
    {
        auto stream = emitter({"STOP"});
        assert(content(stream.emit_token("ST")).empty());
        assert(content(stream.emit_token("ar")) == "STar");
        assert(content(stream.emit_token("<")).empty());
        assert(content(stream.emit_token("x")) == "<x");
    }
    {
        auto stream = emitter();
        assert(content(stream.emit_token("\xE2\x82")).empty());
        assert(content(stream.emit_token("\xAC")) == "\xE2\x82\xAC");
    }
}
