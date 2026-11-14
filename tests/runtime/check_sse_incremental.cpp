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
    if (argc == 2 && std::string(argv[1]) == "--responses-invalid-tool-fixture") {
        const json tools = json::array({{{"type", "function"}, {"function", {{"name", "write"}}}}});
        SseEmitter stream(ApiFormat::RESPONSES, "bad-write", "ds41", 8, tools, nullptr, {}, true);
        auto write = [](const auto &frames) { for (const auto &frame : frames) std::cout << frame; };
        write(stream.emit_start());
        write(stream.emit_token("consider carefully</think>"));
        write(stream.emit_token("<｜DSML｜ calls><｜DSML｜ invoke name=\"write\"><｜DSML｜ parameter name=\"content\" string=\"true\">partial"));
        write(stream.emit_finish(10, nullptr, 20, true));
        return 0;
    }
    // A model-free stream fixture for testing real client parsers as well as
    // the assertions below. No live requests or GPU are required.
    if (argc == 2 && (std::string(argv[1]) == "--responses-fixture" ||
                     std::string(argv[1]) == "--responses-truncated-fixture")) {
        SseEmitter stream(ApiFormat::RESPONSES, "fixture", "ds41", 8,
                          json::array(), nullptr, {}, true);
        auto write = [](const auto &frames) { for (const auto &f : frames) std::cout << f; };
        write(stream.emit_start());
        write(stream.emit_token("consider carefully"));
        write(stream.emit_token("</think>answer"));
        write(stream.emit_finish(9, nullptr,
            std::string(argv[1]) == "--responses-truncated-fixture" ? 9 : -1));
        return 0;
    }

    // Pi's long review write ended with an unclosed DSML argument. An EOS
    // does not make malformed tool syntax a successful empty response.
    for (bool complete : {true, false}) {
        const json tools = json::array({{{"type", "function"}, {"function", {
            {"name", "write"}, {"parameters", {{"type", "object"}, {"properties", {
                {"path", {{"type", "string"}}}, {"content", {{"type", "string"}}}
            }}}}
        }}}});
        SseEmitter stream(ApiFormat::RESPONSES, "dsml-write", "ds41", 8,
                          tools, nullptr, {}, false);
        stream.emit_start();
        stream.emit_token("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n"
            "<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/review.md</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"content\" string=\"true\">");
        for (int i = 0; i < 900; ++i) stream.emit_token("review evidence and source locations\n");
        if (complete) stream.emit_token("</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
        int terminals = 0;
        for (const auto &frame : stream.emit_finish(9531, nullptr, 16384, true)) {
            const auto start = frame.find("data: ");
            if (start == std::string::npos) continue;
            const auto event = json::parse(frame.substr(start + 6));
            const auto type = event.value("type", "");
            if (type == "response.completed" || type == "response.failed") {
                ++terminals;
                assert(type == (complete ? "response.completed" : "response.failed"));
                if (!complete) assert(event.at("response").at("error").at("code") == "invalid_tool_call");
            }
        }
        assert(terminals == 1);
        assert(stream.finish_reason() == (complete ? "tool_calls" : "error"));
        assert(stream.emit_finish(9531).empty());
    }
    for (const auto format : {ApiFormat::OPENAI_CHAT, ApiFormat::ANTHROPIC}) {
        const json tools = json::array({{{"type", "function"}, {"function", {{"name", "write"}}}}});
        SseEmitter stream(format, "invalid-tool", "ds41", 8, tools, nullptr, {}, false);
        stream.emit_start();
        stream.emit_token("<｜DSML｜ calls><｜DSML｜ invoke name=\"write\"><｜DSML｜ parameter name=\"content\" string=\"true\">partial");
        const auto frames = stream.emit_finish(10, nullptr, 20, true);
        assert(stream.error() && stream.error()->code == "invalid_tool_call");
        assert(stream.finish_reason() == "error");
        std::string all; for (const auto &frame : frames) all += frame;
        assert(all.find("error") != std::string::npos);
        assert(all.find("partial") == std::string::npos);
        assert(stream.emit_finish(10).empty());
    }
    // Real Pi failure: the executor reports length, but Responses formerly
    // always sent response.completed. A client must see incomplete + reason.
    for (bool thinking : {false, true}) {
        for (bool eos : {false, true}) {
            SseEmitter stream(ApiFormat::RESPONSES, "cap-fixture", "ds41", 8,
                              json::array(), nullptr, {}, thinking);
            stream.emit_start(); stream.emit_token("partial output");
            GenTimings timings; timings.prefill_s = .01;
            int terminals = 0;
            for (const auto &frame : stream.emit_finish(4, &timings, 4, eos)) {
                const auto start = frame.find("data: ");
                if (start == std::string::npos) continue;
                const auto event = json::parse(frame.substr(start+6));
                const auto type = event.value("type", "");
                if (type != "response.completed" && type != "response.incomplete") continue;
                ++terminals;
                assert(type == (eos ? "response.completed" : "response.incomplete"));
                const auto &response = event.at("response");
                assert(response.at("status") == (eos ? "completed" : "incomplete"));
                assert(response.at("usage").at("output_tokens") == 4);
                if (!eos) assert(response.at("incomplete_details").at("reason") == "max_output_tokens");
            }
            assert(terminals == 1);
            assert(stream.emit_finish(4, &timings, 4, eos).empty());
        }
    }
    {
        // Emulate the observed long coding response cut off inside tool XML.
        // Synthetic chunks make this fast; no weights or token generation.
        const json tools=json::array({{{"type","function"},{"function",{
            {"name","write"},{"parameters",{{"type","object"},{"properties",{
                {"content",{{"type","string"}}}}}}}}}}});
        SseEmitter stream(ApiFormat::RESPONSES,"partial-tool","ds41",36698,tools,nullptr,{},true);
        stream.emit_start();stream.emit_token("prepare file</think>");
        stream.emit_token("<tool_call><function=write><parameter=content>");
        for(int i=0;i<1000;++i)stream.emit_token("def sampled_function(): return 42\n");
        int terminals=0;
        for(const auto &frame:stream.emit_finish(7680,nullptr,7680,false)) {
            const auto start=frame.find("data: ");if(start==std::string::npos)continue;
            const auto event=json::parse(frame.substr(start+6));
            assert(event.value("type","")!="response.completed");
            if(event.value("type","")=="response.incomplete") {
                ++terminals;assert(event.at("response").at("incomplete_details").at("reason")=="max_output_tokens");
            }
        }
        assert(terminals==1);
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
