#include "server/sse_emitter.h"
#include <cassert>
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
int main() {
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
