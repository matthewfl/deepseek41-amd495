// Offline diagnostic: replay a captured real draft input without the target.
#include "deepseek4_dspark.h"
#include "ggml-cuda.h"
#include "replay_draft_manifest.h"
#include "replay_draft_chronology.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace luce::common;
namespace fs = std::filesystem;

static std::vector<float> read(const fs::path &path, size_t count) {
    if (fs::file_size(path) != count * sizeof(float))
        throw std::runtime_error("unexpected capture length: " + path.string());
    std::vector<float> values(count);
    std::ifstream stream(path, std::ios::binary);
    stream.read(reinterpret_cast<char *>(values.data()), count * sizeof(float));
    if (!stream)
        throw std::runtime_error("failed reading " + path.string());
    return values;
}
static void write(const fs::path &path, const std::vector<float> &values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    if (!stream)
        throw std::runtime_error("failed writing " + path.string());
}
static const char *environment(const char *name) {
    const char *value = std::getenv(name);
    return value ? value : "unset";
}

struct NativeDraft {
    ggml_backend_t backend = nullptr;
    DSparkDrafter draft;
    bool loaded = false;
    ~NativeDraft() {
        if (loaded) {
            reset_deepseek4_dspark_runtime_cache();
            deepseek4_release_runtime_graphs(draft.core);
            free_deepseek4_dspark_drafter(draft);
        }
        if (backend)
            ggml_backend_free(backend);
    }
};

int main(int argc, char **argv) {
    bool chronological = false;
    int passes = 1, requested_block = 0;
    std::string alternate;
    if (argc < 3) {
        std::cerr << "Usage: ds41-replay-draft INPUT OUTPUT [--draft MODEL] [--chronological] [--passes N] [--effective-block 2|3]\n";
        return 2;
    }
    for (int i=3; i<argc; ++i) {
        const std::string flag=argv[i];
        if (flag=="--chronological") chronological=true;
        else if (flag=="--effective-block" && i+1<argc) {
            const std::string value=argv[++i];if(value!="2"&&value!="3")return 2;
            requested_block=value=="2"?2:3;
        }
        else if (flag=="--draft" && i+1<argc) alternate=argv[++i];
        else if (flag=="--passes" && i+1<argc) {
            char *end=nullptr;const long n=std::strtol(argv[++i],&end,10);
            if(!end || *end || n<1 || n>8) return 2;
            passes=int(n);
        } else return 2;
    }
    if(!chronological && (passes!=1 || requested_block)) return 2;
    try {
        const fs::path output(argv[2]);
        auto input = ds41_replay::load(argv[1], output);
        const auto &first = input.cases.front().metadata;
        const int context = first.at("context_tokens"), layers = first.at("target_layers"),
                  width = first.at("embedding_dim"), saved_block = first.at("block_size");
        const int block=requested_block?requested_block:saved_block;
        if(chronological) {
            if(!input.batch || context!=128 || saved_block!=2)
                throw std::runtime_error("chronological screen requires a phase manifest with context128/block2");
            std::vector<float> previous;
            int previous_position=-1;
            for(const auto &item:input.cases) {
                auto features=read(item.capture/"features.f32",size_t(context)*layers*width);
                const int position=item.metadata.at("position");
                if(!previous.empty()) ds41_replay::validate_append(previous,previous_position,features,
                    position,context,layers*width);
                previous=std::move(features);previous_position=position;
            }
            setenv("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE","1",1);
        }
        NativeDraft owner;
        owner.backend = ggml_backend_cuda_init(0);
        if (!owner.backend)
            throw std::runtime_error("GPU backend initialization failed");
        const std::string recorded_artifact = first.at("provenance").at("draft_model");
        const std::string artifact = alternate.empty() ? recorded_artifact : alternate;
        if (!fs::is_regular_file(artifact))
            throw std::runtime_error("draft artifact does not exist");
        const auto load_begin = std::chrono::steady_clock::now();
        if (!load_deepseek4_dspark_drafter(artifact, owner.backend, owner.draft, nullptr, context))
            throw std::runtime_error(deepseek4_dspark_last_error());
        owner.loaded = true;
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-load_begin).count();
        auto &draft = owner.draft;
        if ((chronological ? block>draft.block_size : draft.block_size != block) || draft.n_target_layers != layers ||
            draft.core.n_embd != width)
            throw std::runtime_error("artifact dimensions differ from capture");
        const int checkpoint_block=draft.block_size;
        draft.flash_attention = true; // Match serving's post-loader HIP policy.
        if(chronological) {
            nlohmann::json results=nlohmann::json::array(),timings=nlohmann::json::array();
            for(int pass=0;pass<passes;++pass) {
                reset_deepseek4_dspark_runtime_cache();
                auto state=create_deepseek4_dspark_context_state();
                struct RetireGraphsBeforeState {
                    ~RetireGraphsBeforeState(){reset_deepseek4_dspark_runtime_cache();}
                } retire_graphs;
                const uint64_t identity=uint64_t(pass)+1;
                deepseek4_dspark_bind_request(identity,state);
                std::vector<float> previous;
                int previous_position=-1;
                for(const auto &item:input.cases) {
                    auto features=read(item.capture/"features.f32",size_t(context)*layers*width);
                    auto noise=read(item.capture/"noise.f32",size_t(saved_block)*width);
                    std::vector<int32_t> noise_ids(size_t(block),0);
                    {std::ifstream ids(item.capture/"noise_ids.i32",std::ios::binary);
                     if(!ids.read(reinterpret_cast<char*>(noise_ids.data()),saved_block*4))throw std::runtime_error("noise IDs");}
                    if(block>saved_block){
                        std::ifstream config_file(fs::path(item.metadata.at("provenance").at("checkpoint").get<std::string>())/"config.json");
                        nlohmann::json config;config_file>>config;
                        const auto &text=config.contains("text_config")?config["text_config"]:config;
                        const int mask=text.at("dspark_noise_token_id");
                        if(noise_ids[0]!=item.metadata.at("seed_token") || noise_ids[1]!=mask)throw std::runtime_error("official saved mask contract");
                        noise.resize(size_t(block)*width);
                        for(int row=saved_block;row<block;++row){std::copy_n(noise.data()+width,width,noise.data()+size_t(row)*width);noise_ids[row]=mask;}
                    }
                    const int position=item.metadata.at("position");
                    const int appended=previous.empty()?context:ds41_replay::validate_append(previous,
                        previous_position,features,position,context,layers*width);
                    deepseek4_dspark_bind_request(identity,state);
                    std::vector<float> hidden,confidence;
                    const auto begin=std::chrono::steady_clock::now();
                    if(!deepseek4_dspark_draft_forward(owner.backend,draft,noise.data(),features.data(),
                        context,position,hidden,&confidence,block))
                        throw std::runtime_error("chronological forward failed: "+item.name);
                    if(draft.block_size!=checkpoint_block)throw std::runtime_error("immutable checkpoint block changed");
                    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
                    const auto reference=read(item.capture/"hidden.f32",size_t(saved_block)*width);
                    double squared=0.,norm=0.;
                    for(size_t j=0;j<reference.size();++j) {
                        const double delta=double(hidden[j])-reference[j];
                        squared+=delta*delta;norm+=double(reference[j])*reference[j];
                    }
                    if(!std::isfinite(squared)||!std::isfinite(norm))throw std::runtime_error("nonfinite replay hidden");
                    bool repeat_exact=true;
                    if(pass) {
                        repeat_exact=hidden==read(item.output/"hidden.f32",hidden.size()) &&
                            confidence==read(item.output/"confidence_hidden.f32",confidence.size());
                        if(!repeat_exact)throw std::runtime_error("whole-phase hidden/confidence repeat differs: "+item.name);
                    }
                    timings.push_back({{"case",item.name},{"pass",pass},{"position",position},
                        {"projected_rows",appended},{"core_wall_ms",ms},
                        {"captured_hidden_relative_l2",std::sqrt(squared/std::max(norm,1e-300))},
                        {"whole_phase_repeat_exact",repeat_exact}});
                    if(pass==0) {
                        fs::create_directories(item.output);
                        write(item.output/"hidden.f32",hidden);write(item.output/"confidence_hidden.f32",confidence);
                        {std::ofstream ids(item.output/"noise_ids.i32",std::ios::binary);
                         ids.write(reinterpret_cast<const char*>(noise_ids.data()),noise_ids.size()*4);if(!ids)throw std::runtime_error("noise ID write");}
                        write(item.output/"noise.f32",noise);
                        auto metadata=item.metadata;
                        metadata["provenance"]["draft_model"]=artifact;
                        metadata["block_size"]=block;metadata["hidden_shape"]={block,width};metadata["noise_shape"]={block,width};
                        metadata["replay"]={{"capture_directory",item.capture.string()},
                            {"effective_draft_model",artifact},{"recorded_draft_model",recorded_artifact},{"chronological",true},
                            {"first_window_initialization",context},{"projected_rows",appended},
                            {"captured_block",saved_block},{"effective_block",block},{"captured_reference_columns",saved_block},
                            {"context_cache",true},{"reference_linear",environment("LUCE_DS41_DSPARK_REFERENCE_LINEAR")},
                            {"reference_qat",environment("LUCE_DS41_DSPARK_REFERENCE_QAT")},
                            {"input_rms",environment("LUCE_DS41_DSPARK_INPUT_RMS")}};
                        std::ofstream saved(item.output/"metadata.json");saved<<metadata.dump(2)<<'\n';
                        if(!saved)throw std::runtime_error("chronological metadata write failed");
                        auto entry=item.entry;entry["capture"]=item.output.string();
                        entry["source_capture"]=item.capture.string();entry["position"]=position;
                        results.push_back(std::move(entry));
                    }
                    previous=std::move(features);previous_position=position;
                }
                // The guard drops TLS bindings and graphs before the phase
                // state's final strong owner, including exceptional exits.
            }
            fs::create_directories(output);
            nlohmann::json manifest={{"schema","ds41-draft-chronological-replay-v1"},
                {"source_manifest",input.source.string()},{"draft_model",artifact},{"model_loads",1},
                {"load_wall_s",load_s},{"passes",passes},{"context_cache",true},
                {"initial_window_caveat","first128 rows initialized as one projection; prior serving history not recreated"},
                {"cases",results},{"timings",timings}};
            std::ofstream saved(output/"manifest.json");saved<<manifest.dump(2)<<'\n';
            if(!saved)throw std::runtime_error("chronological manifest write failed");
            return 0;
        }
        nlohmann::json results = nlohmann::json::array();
        for (const auto &item : input.cases) {
            // Cases may come from different requests/positions. Reset numerical
            // graph/KV cache state, but retain the one loaded checkpoint.
            reset_deepseek4_dspark_runtime_cache();
            auto features = read(item.capture / "features.f32", size_t(context) * layers * width);
            auto noise = read(item.capture / "noise.f32", size_t(block) * width);
            std::vector<float> hidden, confidence;
            const int position = item.metadata.at("position");
            const auto forward_begin = std::chrono::steady_clock::now();
            if (!deepseek4_dspark_draft_forward(owner.backend, draft, noise.data(), features.data(),
                                                context, position, hidden, &confidence))
                throw std::runtime_error("standalone draft forward failed: " + item.name);
            const double forward_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-forward_begin).count();
            // A second identical input isolates warmed graph execution from
            // construction. Full feature uploads remain in this measurement.
            std::vector<float> warm_hidden, warm_confidence;
            const auto warm_begin = std::chrono::steady_clock::now();
            if (!deepseek4_dspark_draft_forward(owner.backend, draft, noise.data(), features.data(),
                                                context, position, warm_hidden, &warm_confidence))
                throw std::runtime_error("warmed standalone draft forward failed: " + item.name);
            const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now()-warm_begin).count();
            if (warm_hidden != hidden || warm_confidence != confidence)
                throw std::runtime_error("identical replay changed outputs: " + item.name);
            fs::create_directories(item.output);
            write(item.output / "hidden.f32", hidden);
            write(item.output / "confidence_hidden.f32", confidence);
            auto metadata = item.metadata;
            metadata["replay"] = {
                {"capture_directory", item.capture.string()},
                {"case_name", item.name},
                {"recorded_draft_model", recorded_artifact},
                {"effective_draft_model", artifact},
                {"artifact_override", !alternate.empty()},
                {"forward_wall_s", forward_s},
                {"warm_forward_wall_s", warm_s},
                {"identical_warm_output", true},
                {"timing_includes_graph_initialization", true},
                {"reference_linear", environment("LUCE_DS41_DSPARK_REFERENCE_LINEAR")},
                {"reference_qat", environment("LUCE_DS41_DSPARK_REFERENCE_QAT")},
                {"input_rms", environment("LUCE_DS41_DSPARK_INPUT_RMS")}};
            std::ofstream saved(item.output / "metadata.json");
            saved << metadata.dump(2) << '\n';
            saved.close();
            if (!saved)
                throw std::runtime_error("case metadata write failed");
            auto result = item.entry;
            result["name"] = item.name;
            result["capture"] = item.capture.string();
            result["output"] = item.output.string();
            result["position"] = position;
            result["forward_wall_s"] = forward_s;
            result["warm_forward_wall_s"] = warm_s;
            results.push_back(std::move(result));
            std::cerr << "[draft-replay] case " << item.name << " complete (" << results.size()
                      << '/' << input.cases.size() << ")\n";
        }
        if (input.batch) {
            nlohmann::json manifest = {{"schema", "ds41-draft-native-replay-batch-v1"},
                                       {"source_manifest", input.source.string()},
                                       {"draft_model", artifact},
                                       {"model_loads", 1},
                                       {"load_wall_s", load_s},
                                       {"recorded_draft_model", recorded_artifact},
                                       {"artifact_override", !alternate.empty()},
                                       {"cases", results}};
            std::ofstream saved(output / "manifest.json");
            saved << manifest.dump(2) << '\n';
            saved.close();
            if (!saved)
                throw std::runtime_error("batch manifest write failed");
        }
    } catch (const std::exception &error) {
        std::cerr << "draft replay: " << error.what() << '\n';
        return 1;
    }
}
