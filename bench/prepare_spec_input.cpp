// CPU-only: use exact serving renderer and GGUF metadata tokenizer.
#include "server/chat_template.h"
#include "server/tokenizer.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace luce::common;
using json=nlohmann::json;
int main(int argc,char **argv) try {
    if(argc!=4) {std::cerr<<"Usage: prepare-spec-input MODEL.gguf HTTP_RESULTS.json OUTPUT.json\n";return 2;}
    json results;{std::ifstream stream(argv[2]);stream>>results;}
    Tokenizer tokenizer;
    if(!tokenizer.load_from_gguf(argv[1]))throw std::runtime_error("metadata tokenizer load failed");
    auto encode=[&](const std::string &label) {
        for(const auto &request:results.at("requests"))if(request.at("label")==label) {
            std::vector<ChatMessage> messages;
            for(const auto &message:request.at("request_messages")) {
                ChatMessage m;m.role=message.at("role");m.content=message.at("content");messages.push_back(std::move(m));
            }
            auto text=render_chat_template(messages,ChatFormat::DEEPSEEK41,true,false,"","none");
            auto ids=tokenizer.encode(text);
            if(ids.size()!=request.at("actual_prompt_tokens").get<size_t>())throw std::runtime_error(label+" native token count differs from HTTP");
            return ids;
        }
        throw std::runtime_error("missing request "+label);
    };
    const auto cold=encode("cold64k"),continued=encode("continued64k");
    if(cold.size()!=65536 || continued.size()<=cold.size() || !std::equal(cold.begin(),cold.end(),continued.begin()))
        throw std::runtime_error("continuation does not retain exact 65536 cold IDs");
    json input={{"tokens",continued},{"prefix_tokens",cold.size()},{"outputs",128},{"repeats",2},
                {"source_http_results",argv[2]},{"source_model_tokenizer_metadata",argv[1]},
                {"native_renderer","render_chat_template(DEEPSEEK41,true,false,empty_tools,none)"},
                {"native_tokenizer","Tokenizer::load_from_gguf(no_alloc=true,ctx=nullptr); encode"},
                {"cold_native_tokens",cold.size()},{"continued_native_tokens",continued.size()},
                {"exact_cold_prefix_preserved",true}};
    std::ofstream stream(argv[3]);stream<<input.dump()<<'\n';if(!stream)throw std::runtime_error("output write failed");
    std::cerr<<"PASS native cold="<<cold.size()<<" continuation="<<continued.size()<<" exact prefix; metadata only\n";
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
