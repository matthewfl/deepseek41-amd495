// Test-only normal backend generator + existing inspection lease. No runtime API edits.
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "server/tokenizer.h"
#include "server/chat_template.h"
#include "ggml-cuda.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <memory_resource>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
using namespace luce::common;using json=nlohmann::json;
static void need(bool x,const char*m){if(!x)throw std::runtime_error(m);}
static json load(const char*p){std::ifstream f(p);need(bool(f),"input open");json j;f>>j;return j;}
static void save(const std::filesystem::path&p,const json&j){need(!std::filesystem::exists(p),"exclusive receipt");std::ofstream f(p);f<<j.dump(2)<<'\n';need(bool(f),"write receipt");}
static std::string render(const std::string&s){ChatMessage m;m.role="user";m.content=s;return render_chat_template({m},ChatFormat::DEEPSEEK41,true,false,"","low");}
static json prepare(const char*model){
 Tokenizer t;need(t.load_from_gguf(model),"native tokenizer metadata");json cases=json::array();
 const char*corpora[]={"Memory ownership, asynchronous reads, numerical precision and request scheduling interact during inference. Measurements should isolate each mechanism and preserve request state.\n","Sunlight, water temperature, oxygen, nutrient supply and mixing influence lake ecosystems. Samples at different depths and times help distinguish causation from correlation.\n"};
 const char*tasks[]={"Explain how to measure these interactions and preserve correctness.","Propose a controlled experiment and discuss sampling uncertainty."};
 const char*held[]={"Memory ownership and request scheduling must be measured separately before changing numerical precision, and every output should be checked against an independent reference before drawing conclusions.","Controlled measurements distinguish changes in nutrient supply from seasonal temperature and mixing effects, while repeated samples at several depths quantify uncertainty and guard against misleading correlations."};
 for(int c=0;c<2;++c){int target=c?4097:2049;std::string bulk;while(t.encode(render(bulk+tasks[c])).size()<size_t(target+256))bulk+=corpora[c];size_t lo=0,hi=bulk.size(),best=0;while(lo<=hi){size_t mid=(lo+hi)/2;auto n=t.encode(render(bulk.substr(0,mid)+"\n"+tasks[c])).size();if(n<=size_t(target-64)){best=mid;lo=mid+1;}else{if(!mid)break;hi=mid-1;}}std::string body=bulk.substr(0,best),text;std::vector<int32_t>ids;bool found=false;for(int pad=0;pad<=256;++pad){text=render(body+std::string(size_t(pad),' ')+"\n"+tasks[c]);ids=t.encode(text);if(ids.size()==size_t(target)){found=true;break;}}
 // Reliable native-token filler; full re-tokenization confirms every final prompt.
 if(!found){for(int pad=0;pad<=256;++pad){std::string fill;for(int i=0;i<pad;++i)fill+=" x";text=render(body+fill+"\n"+tasks[c]);ids=t.encode(text);if(ids.size()==size_t(target)){found=true;break;}}}
 need(found,"exact native token prompt fitting");auto forced=t.encode(held[c]);need(forced.size()>=16,"heldout16 tokens");forced.resize(16);for(auto x:forced)need(x>=0&&x<t.vocab_size()&&x!=t.eos_id()&&x!=t.eos_chat_id()&&!t.is_added_token(x),"ordinary heldout token");cases.push_back({{"name",c?"science4097":"systems2049"},{"prompt_tokens",target},{"prompt_text",text},{"prompt_ids",ids},{"forced_token_ids",forced},{"heldout_text",held[c]}});
 }
 return {{"model",model},{"vocab",t.vocab_size()},{"tokenizer","native Tokenizer::encode + DEEPSEEK41 render low"},{"cases",cases}};
}
int main(int argc,char**argv){setvbuf(stdout,nullptr,_IONBF,0);try{
 need(argc==4,"--prepare model manifest OR --run manifest outdir");
 if(std::string(argv[1])=="--prepare"){save(argv[3],prepare(argv[2]));puts("CPU_NATIVE_PROMPTS_PASS no_backend_init");return 0;}
 need(std::string(argv[1])=="--run"&&std::getenv("DS41_HC_MODEL_QUALITY_RUN"),"reviewed actual model run");auto manifest=load(argv[2]);std::filesystem::path out=argv[3];need(std::filesystem::exists(out)&&std::filesystem::is_empty(out),"fresh existing output directory");
 need(std::getenv("LUCE_DS4_SPEC")&&std::string(std::getenv("LUCE_DS4_SPEC"))=="0","explicit speculation OFF");
 const char*arm=std::getenv("LUCE_DS41_HC_F32_RMS_DOT");need(arm&&(std::string(arm)=="0"||std::string(arm)=="1"),"fixed HC arm before init");
 DeepSeek4BackendConfig cfg;cfg.model_path=manifest.at("model");cfg.device.backend=PlacementBackend::Hip;cfg.device.gpu=0;cfg.device.max_ctx=401408;cfg.max_ctx=401408;cfg.chunk=2048;cfg.max_concurrency=4;cfg.prefill_mode=PrefillAttentionMode::Dense;cfg.ds41_hilo_policy=Ds41HiloPolicy::NativeOnly;cfg.paged_attention=false;
 // Normal monolithic Generate API; no private short-context quality sandbox.
 DeepSeek4Backend b(cfg);need(b.init(),"actual normal model init");need(!b.spec_enabled_&&!b.spec_requested_,"speculation actually inactive");need(b.w_.n_vocab==manifest.at("vocab").get<int>(),"actual vocabulary");need(b.w_.hc_staggered_pre&&b.w_.n_hc==4&&b.w_.n_embd==5120&&std::isfinite(b.w_.hc_eps)&&b.w_.hc_eps>0,"actual HC staggered/shape/eps metadata");
 for(int layer=0;layer<b.w_.n_layer;++layer){for(auto*t:{b.w_.layers[layer].hc_attn_fn,b.w_.layers[layer].hc_ffn_fn}){need(t&&t->type==GGML_TYPE_F32&&t->ne[0]==20480&&t->ne[1]==24&&ggml_is_contiguous(t),"actual F32 HC coefficient tensor");std::string name=t->name;auto end=name.find('.',4);bool digits=end!=std::string::npos&&end>4;for(size_t q=4;digits&&q<end;++q)digits=name[q]>='0'&&name[q]<='9';need(name.rfind("blk.",0)==0&&digits&&(name.substr(end)==".hc_attn_fn.weight"||name.substr(end)==".hc_ffn_fn.weight"),"actual checkpoint HC role names");printf("HC_ELIGIBILITY layer%d name%s F32_20480x24 eps%.9g staggered1\n",layer,name.c_str(),b.w_.hc_eps);}}
 auto registry=b.w_.adaptive_runtime;need(bool(registry),"adaptive actual registry");auto stream=(hipStream_t)ggml_backend_cuda_get_stream(b.backend_);
 auto foreground=b.acquire_foreground_activity();need(bool(foreground),"foreground lease");registry->wait_for_execution_ready();registry->prepare_model_admission(stream);registry->require_baseline_ready();
 auto pool=registry->owner_metadata_pool();std::pmr::vector<uint8_t>backup(pool->resource());backup.resize(registry->owner_freeze_journal_bytes());need(backup.size()>0,"admitted journal backup");
 auto freeze=registry->acquire_owner_freeze(stream,pool,backup.data(),backup.size());const auto fingerprint=registry->frozen_roster_fingerprint();need(!fingerprint.empty(),"frozen content fingerprint");json receipt={{"HC_arm",arm},{"roster_fingerprint",fingerprint},{"journal_backup_bytes",backup.size()},{"vocab",b.w_.n_vocab},{"context",b.cache_.max_ctx},{"paged_attention",false},{"normal_generate",true},{"cases",json::array()}};printf("OWNER_FREEZE fingerprint%s journalbytes%zu context%d\n",fingerprint.c_str(),backup.size(),b.cache_.max_ctx);
 for(const auto&c:manifest.at("cases")){std::string name=c.at("name"),prefix=(out/name).string(),tokens;auto forced=c.at("forced_token_ids").get<std::vector<int32_t>>();need(forced.size()==16,"forced16");for(auto x:forced)tokens+=std::to_string(x)+" ";setenv("LUCE_DS41_QUALITY_FORCE_TOKENS",tokens.c_str(),1);setenv("LUCE_DS41_QUALITY_DECODE_LOGITS_PREFIX",prefix.c_str(),1);unsetenv("LUCE_DS41_QUALITY_LOGITS_OFFSET");GenerateRequest req;req.prompt=c.at("prompt_ids").get<std::vector<int32_t>>();req.n_gen=16;req.do_sample=false;req.force_ar_decode=true;need(req.prompt.size()==c.at("prompt_tokens").get<size_t>(),"exact native prefix");DaemonIO io;auto start=std::chrono::steady_clock::now();auto result=b.generate_impl(req,io);need(result.ok(),"normal generation result");need(!result.spec_decode_ran&&result.tokens==forced&&!io.is_cancelled(),"exact heldout continuation commits");need(hipStreamSynchronize(stream)==hipSuccess,"completion fence");need(registry->frozen_roster_fingerprint()==fingerprint,"same frozen roster after case");need(b.cache_.cur_pos==int(req.prompt.size()+15),"normal forceddecode cache position");for(int i=0;i<16;++i)need(std::filesystem::file_size(prefix+"-"+std::to_string(i)+".bin")==size_t(b.w_.n_vocab)*4,"all full vocab rows");receipt["cases"].push_back({{"name",name},{"prompt_tokens",req.prompt.size()},{"forced_token_ids",forced},{"logits_prefix",prefix},{"prefill_s",result.prefill_s},{"decode_s",result.decode_s},{"wall_s",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},{"cache_position",b.cache_.cur_pos}});printf("CASE_PASS %s prompt%zu generated16 same_fingerprint1\n",name.c_str(),req.prompt.size());}
 need(hipStreamSynchronize(stream)==hipSuccess,"final fence");deepseek4_release_retry_scratch(b.cache_,b.moe_hybrid_.get());deepseek4_release_runtime_graphs(b.w_);need(hipStreamSynchronize(stream)==hipSuccess,"graph retirement fence");need(registry->frozen_roster_fingerprint()==fingerprint,"final frozen roster");freeze.reset();registry->require_execution_ready();backup.clear();backup.shrink_to_fit();foreground.reset();receipt["owner_invariants_pass"]=true;save(out/"quality-receipt.json",receipt);registry.reset();b.shutdown();puts("ALL_CHECKS_PASS actual_model_HC_fixed_roster_forceddecode");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
