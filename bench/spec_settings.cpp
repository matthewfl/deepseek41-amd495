// One loaded serving backend, one captured prefix, quiescent settings changes.
#include "deepseek4/deepseek4_backend.h"
#include "spec_settings_report.h"
#include "common/official_fp4_index.h"
#include <set>
#include <nlohmann/json.hpp>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace luce::common;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static void require(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
static void setting(const char *name, const char *value) {
    require(setenv(name, value, 1) == 0, std::string("setenv ") + name);
}
struct Mode { const char *name, *width, *adaptive, *buckets; const char *head_groups="2"; const char *confidence="0"; };
extern char **environ;
static json effective_environment() {
    json env=json::object();
    for(char **entry=environ;*entry;++entry) {
        const std::string line=*entry; const auto split=line.find('=');
        const auto key=line.substr(0,split);
        if(key.rfind("LUCE_",0)==0 || key.rfind("GGML_",0)==0 || key.rfind("DS41_",0)==0)
            env[key]=line.substr(split+1);
    }
    return env;
}
static std::string file_sha256(const char *path) {
    std::ifstream file(path,std::ios::binary); require(bool(file),"hash input open");
    ds41_official::detail::Sha256Ctx hash; ds41_official::detail::sha256_init(hash);
    std::array<uint8_t,65536> buffer{};
    while(file) {file.read(reinterpret_cast<char*>(buffer.data()),buffer.size());
        ds41_official::detail::sha256_update(hash,buffer.data(),size_t(file.gcount()));}
    require(file.eof(),"hash read failed");
    return ds41_official::detail::sha256_final(hash);
}
static json run(SeqEngine &engine, const std::vector<int32_t> &prompt,
                PrefixStoreRef checkpoint, bool capture, int outputs, uint64_t request) {
    SamplerCfg sampler; sampler.temp = 0; sampler.top_k = 0;
    PrefixStorePlan prefix;
    prefix.restore_points = {checkpoint.tokens};
    if (capture) prefix.capture = {request, checkpoint};
    else prefix.restore = checkpoint;
    const auto begin = Clock::now();
    const auto admitted = engine.admit_with_prefix(request, prompt, sampler, prefix);
    require(admitted.status == SeqEngine::AdmitResult::Status::admitted, "admission: " + admitted.error);
    const int slot = admitted.slot;
    struct Retire { SeqEngine &engine; int slot; ~Retire() { engine.retire(slot); } } retire{engine,slot};
    if (!capture) require(admitted.prefix_store.restored == checkpoint, "checkpoint not restored");
    bool saved = false;
    int32_t pending = -1;
    for (;;) {
        SeqEngine::StepPlan plan;
        const auto limits = engine.step_plan_limits(0);
        plan.prefills.push_back({slot, limits.max_prefill_tokens_per_sequence});
        const auto result = engine.step(plan);
        require(result.ok(), "prefill: " + result.error);
        require(result.prefills.size() == 1, "prefill output count");
        const auto &out = result.prefills[0];
        require(out.status != SeqEngine::PrefillOutput::Status::failed, "prefill: " + out.error);
        if (out.prefix_store.status == PrefixStoreEvent::Status::failed)
            throw std::runtime_error("capture: " + out.prefix_store.error);
        saved |= out.prefix_store.status == PrefixStoreEvent::Status::saved;
        if (out.status == SeqEngine::PrefillOutput::Status::completed) { pending = out.token; break; }
    }
    require(!capture || saved, "checkpoint capture missing");
    const auto decode_begin = Clock::now();
    std::vector<int32_t> tokens{pending};
    json rounds = json::array();
    uint64_t accepted = 0, proposed = 0;
    while (int(tokens.size()) < outputs) {
        SeqEngine::StepPlan plan;
        plan.decode.push_back({slot, pending, true, outputs - int(tokens.size())});
        require(engine.reserve_decode(plan), "decode capacity");
        const auto step_begin = Clock::now();
        const auto result = engine.step(plan);
        const double seconds = std::chrono::duration<double>(Clock::now()-step_begin).count();
        require(result.ok(), "decode: " + result.error);
        require(result.decode.size() == 1, "decode output count");
        const auto &out = result.decode[0];
        require(!out.failed, "decode: " + out.error);
        tokens.insert(tokens.end(), out.committed_tokens.begin(), out.committed_tokens.end());
        tokens.push_back(out.token); pending = out.token;
        accepted += out.spec_accepted; proposed += out.spec_proposed;
        rounds.push_back({{"seconds",seconds},{"outputs",out.committed_tokens.size()+1},
                          {"accepted",out.spec_accepted},{"proposed",out.spec_proposed}});
    }
    const double decode_s = std::chrono::duration<double>(Clock::now()-decode_begin).count();
    return {{"request",request},{"restored_prefix",admitted.prefix_store.restored.tokens},
            {"prefill_s",std::chrono::duration<double>(decode_begin-begin).count()},
            {"decode_s",decode_s},{"sustained_tps",outputs>1?(tokens.size()-1)/decode_s:0.0},
            {"outputs_per_round",rounds.empty()?0.0:double(tokens.size()-1)/rounds.size()},
            {"accepted",accepted},{"proposed",proposed},{"tokens",tokens},{"rounds",rounds}};
}
int main(int argc, char **argv) try {
    if (argc != 5) {
        std::cerr << "Usage: ds41-bench-spec-settings MODEL DRAFT INPUT.json OUTPUT.json\n"
                     "Input: {tokens:[...], prefix_tokens:65536, outputs:128, repeats:2}.\n"
                     "Supply normal serving executor environment; this tool freezes autopromotion.\n";
        return 2;
    }
    json input; { std::ifstream file(argv[3]); require(bool(file),"input open"); file >> input; }
    const auto prompt = input.at("tokens").get<std::vector<int32_t>>();
    const int prefix_tokens = input.value("prefix_tokens",65536), outputs = input.value("outputs",128), repeats = input.value("repeats",2);
    require(prefix_tokens > 0 && prefix_tokens < int(prompt.size()), "require a nonempty suffix after prefix");
    require(outputs >= 2 && outputs <= 1024 && repeats >= 1 && repeats <= 10, "invalid bounded output/repeat count");
    const Mode modes[]={{"fixed3-exact-maps","3","0","0"},
                        {"fixed2-buckets","2","0","1"},
                        {"fixed3-buckets","3","0","1"},
                        {"fixed3-buckets-head1","3","0","1","1"},
                        {"fixed2-buckets-head1","2","0","1","1"},
                        {"fixed4-buckets-head1","4","0","1","1"},
                        {"fixed5-buckets-head1","5","0","1","1"},
                        {"adaptive5-buckets-head1","5","1","1","1"},
                        {"adaptive3-buckets-head1","3","1","1","1"},
                        {"adaptive3-no-confidence-buckets","3","1","1"},
                        {"fixed4-buckets","4","0","1"},
                        {"fixed5-buckets","5","0","1"},
                        {"adaptive5-no-confidence-buckets","5","1","1"},
                        {"adaptive5-confidence-buckets-head1","5","1","1","1","1"},
                        {"adaptive3-confidence-buckets-head1","3","1","1","1","1"}};
    std::vector<Mode> selected;
    const auto requested=input.value("modes",std::vector<std::string>{});
    if(requested.empty()) selected.assign(std::begin(modes),std::begin(modes)+13); // Preserve legacy default grid.
    else for(const auto &name:requested) {
        const auto found=std::find_if(std::begin(modes),std::end(modes),
                                     [&](const Mode &mode){return name==mode.name;});
        require(found!=std::end(modes),"unknown mode: "+name);
        selected.push_back(*found);
    }
    std::set<std::string> unique_modes;
    for(const auto &mode:selected)
        require(unique_modes.insert(mode.name).second,"duplicate mode: "+std::string(mode.name));
    require(selected.size()<=16,"at most 16 modes per grid");
    const int mode_count=int(selected.size());
    require(std::string(selected.front().name)=="fixed3-exact-maps",
            "first mode must be fixed3-exact-maps for the token reference");
    setting("LUCE_DS41_AUTOPROMOTE","0");
    setting("LUCE_DS41_CAPTURE_SAMPLES","1");
    setting("LUCE_DS41_SPEC_MIN_PROB_RATIO","1");
    setting("LUCE_DS41_PAGED_MAP_BUCKETS","1"); // Admit the larger metadata envelope before comparing both modes.
    setting("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS","2");
    setting("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS","2");
    setting("LUCE_DS4_SPEC_Q","5"); setting("LUCE_DS4_ADAPTIVE_WIDTH","0"); setting("LUCE_DS4_CONFIDENCE_WIDTH","0");
    DeepSeek4BackendConfig config;
    config.model_path=argv[1]; config.draft_path=argv[2];
    config.device.backend=PlacementBackend::Hip; config.device.gpu=0;
    config.draft_device=config.device; config.max_ctx=73728; config.device.max_ctx=config.max_ctx;
    config.chunk=8192; config.prefill_mode=PrefillAttentionMode::Dense;
    config.fused_decode=false; config.paged_attention=true; config.max_concurrency=2;
    DeepSeek4Backend backend(config);
    require(backend.init(), "backend initialization");
    auto *engine=backend.seq_engine();
    require(engine && engine->supports_prefix_store(), "paged prefix engine required");
    require(prompt.size()+outputs+8 < size_t(engine->max_context()), "context bound");
    const PrefixStoreRef checkpoint{1,prefix_tokens};
    json report={{"model",argv[1]},{"draft",argv[2]},{"input",argv[3]},
                 {"comparison_only_frozen_publications",true},{"strict_greedy",true},
                 {"cases",json::array()}};
    report["input_sha256"]=file_sha256(argv[3]);
    report["executable_sha256"]=file_sha256("/proc/self/exe");
    report["startup_environment"]=effective_environment();
    report["reference_mode"]=selected.front().name;
    report["checkpoint_payload_hashes"]="not reread; model/draft paths identify supplied artifacts";
    report["capture"]=run(*engine,prompt,checkpoint,true,2,1000);
    std::vector<int32_t> reference;
    bool token_equal=true;
    auto save=[&] { std::ofstream file(argv[4]); require(bool(file),"output open"); file << report.dump(2) << '\n'; };
    for(int repeat=0;repeat<repeats;++repeat) for(int pos=0;pos<mode_count;++pos) {
        const auto &mode=selected[repeat%2?mode_count-1-pos:pos];
        setting("LUCE_DS4_SPEC_Q",mode.width);
        setting("LUCE_DS4_ADAPTIVE_WIDTH",mode.adaptive);
        setting("LUCE_DS4_CONFIDENCE_WIDTH",mode.confidence);
        setting("LUCE_DS41_PAGED_MAP_BUCKETS",mode.buckets);

        setting("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS",mode.head_groups);
        auto result=run(*engine,prompt,checkpoint,false,outputs,2000+repeat*mode_count+pos);
        result["mode"]=mode.name; result["repeat"]=repeat;
        result["effective_environment"]=effective_environment();
        result["settings"]={{"width",std::atoi(mode.width)},{"adaptive",std::atoi(mode.adaptive)!=0},{"confidence",std::atoi(mode.confidence)!=0},{"buckets",std::atoi(mode.buckets)!=0},{"head_groups",std::atoi(mode.head_groups)}};
        const auto tokens=result.at("tokens").get<std::vector<int32_t>>();
        if(reference.empty()) reference=tokens;
        const bool equal=tokens==reference; token_equal &= equal;
        result["tokens_equal_reference"]=equal;
        result["tokens_equal_first_fixed3"]=equal; // Legacy field; see reference_mode.
        report["cases"].push_back(std::move(result));
        std::cerr << "[settings-bench] " << mode.name << " repeat=" << repeat << " "
                  << report["cases"].back().at("sustained_tps") << " TPS equal=" << equal << '\n';
        save();
    }
    report["final_backend"]=json::parse(backend.serving_metrics_json());
    report["execution_completed"]=true;
    report["all_tokens_equal"]=token_equal;
    save(); // Preserve completed cases and raw metrics before interpreting telemetry.
    const int status=finalize_spec_settings_report(report,token_equal);
    engine->discard_prefix_store(checkpoint);
    save();
    if(status==2) std::cerr << "[settings-bench] timing comparison complete; owner publication counters unavailable\n";
    return status;
} catch (const std::exception &error) { std::cerr << "[settings-bench] " << error.what() << '\n'; return 1; }
