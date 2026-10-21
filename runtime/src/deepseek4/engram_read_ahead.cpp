#include "engram_read_ahead.h"
#include "deepseek4_internal.h"
#include "deepseek4_engram.h"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
namespace luce::common {
// A layer-major pass's Engram rows, read on a worker thread ahead of the
// layers that apply them: every band's rows of the first Engram layer, then
// of the next. The tables (V4.1: 2 x 101 GB inside the GGUF) are larger than
// host memory, so these are mostly random drive reads; read in the step they
// stall the pass at each band's first Engram layer. keys[band] has the layout
// ds4_engram_read_keys produces, so the band's step finds it complete.
struct DeepSeek4EngramReadAhead::Impl {
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<std::vector<float>>> layer_keys;
    bool layer_scoped=false;
    // Adaptive rows have two admitted, locked payload owners at most. A slot
    // cannot be reused until its consumer has fenced GPU reads and advanced
    // consumed; no whole-layer or pageable numerical cache is constructed.
    bool pinned=false;
    std::array<std::shared_ptr<luce::deepseek4::SharedImmutableArray<float>>,2> pinned_keys;
    int consumed=0;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    int done = 0;  // (Engram layer, band) reads completed, in order
    bool failed = false;
    std::atomic<bool> stop{false};
    int n_bands = 0;
    int read_ahead_bands = 0;  // zero keeps the qualified whole-layer policy
    std::string err;

    void start(const DeepSeek4Weights & w, const DeepSeek4EngramTokens & before,
               const int32_t * token_ids, int kv_start, const std::vector<int> & bands, bool scoped,std::shared_ptr<luce::common::PinnedOwnerPool> metadata,Reservation reserve) {
        const DeepSeek4EngramRuntime * engram = w.engram_runtime.get();
        n_bands = (int) bands.size();
        pinned=bool(metadata);
        if(pinned&&!reserve)throw std::invalid_argument("Engram read-ahead missing admission provider");
        layer_scoped=scoped||pinned;
        if(pinned)read_ahead_bands=2;
        if(layer_scoped&&!pinned) if(const char * value=std::getenv("LUCE_DS41_ENGRAM_READ_AHEAD_BANDS")) {
            char * end=nullptr;const long requested=std::strtol(value,&end,10);
            if(*value && end && !*end && requested>=1 && requested<=64)read_ahead_bands=(int)requested;
            else std::fprintf(stderr,"[ds41-engram-keys] invalid read-ahead window; retaining whole-layer policy\n");
        }
        keys.resize(bands.size());
        if(layer_scoped&&!pinned) {layer_keys.resize(engram->n_layers());for(auto & layer:layer_keys)layer.resize(bands.size());}
        if(!layer_scoped) for (size_t bi = 0; bi < bands.size(); ++bi) {
            keys[bi].resize((size_t) engram->n_layers() * (size_t) bands[bi] * engram->key_floats());
        }
        worker = std::thread([this, engram, before, token_ids, kv_start, bands,metadata,reserve=std::move(reserve)]() {
          try {
            for (int l = 0; l < engram->n_layers(); ++l) {
                if(layer_scoped && l>0) {
                    std::unique_lock<std::mutex> lock(mu);
                    cv.wait(lock,[&]{return consumed>=l*n_bands || stop.load(std::memory_order_relaxed);});
                    if(stop.load(std::memory_order_relaxed))return;
                }
                int first = 0;
                for (size_t bi = 0; bi < bands.size(); ++bi) {
                    if(layer_scoped && read_ahead_bands>0) {
                        std::unique_lock<std::mutex> lock(mu);
                        const int ordinal=l*n_bands+(int)bi;
                        cv.wait(lock,[&]{return ordinal-consumed<read_ahead_bands || stop.load(std::memory_order_relaxed);});
                        if(stop.load(std::memory_order_relaxed))return;
                    }
                    if (stop.load(std::memory_order_relaxed)) return;
                    const int count = bands[bi];
                    // The context the band's step would hash from.
                    DeepSeek4EngramTokens ctx = before;
                    for (int t = std::max(0, first - DeepSeek4EngramTokens::kSize); t < first; ++t) {
                        ctx.put(kv_start + t, token_ids[t]);
                    }
                    std::string read_err;
                    bool ok=false;
                    std::shared_ptr<luce::deepseek4::SharedImmutableArray<float>> completed;
                    if(pinned) {
                        const size_t elements=size_t(count)*engram->key_floats();
                        const size_t page=size_t(::sysconf(_SC_PAGESIZE));
                        if(elements>(SIZE_MAX-page)/sizeof(float))throw std::bad_alloc();
                        const size_t bytes=(elements*sizeof(float)+page-1)/page*page;
                        auto ticket=reserve(bytes);
                        if(!ticket)throw std::runtime_error("Engram read-ahead lacks mandatory physical admission");
                        auto values=luce::deepseek4::SharedImmutableArray<float>::allocate_and_fill(elements,std::move(ticket),metadata,
                            [&](float *destination,size_t){ok=engram->read_layer(ctx,token_ids+first,kv_start+first,size_t(count),l,destination,&read_err);});
                        completed=luce::common::pinned_shared_owner<luce::deepseek4::SharedImmutableArray<float>>(metadata,std::move(values));
                    } else {
                        auto & dest=layer_scoped?layer_keys[(size_t)l][bi]:keys[bi];
                        if(layer_scoped)dest.resize((size_t)count*engram->key_floats());
                        ok=engram->read_layer(ctx,token_ids+first,kv_start+first,size_t(count),l,
                            dest.data()+(layer_scoped?0:size_t(l)*size_t(count)*engram->key_floats()),&read_err);
                    }
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        if (ok) {
                            if(pinned)pinned_keys[(size_t(l)*size_t(n_bands)+bi)%2]=std::move(completed);
                            ++done;
                        }
                        else { failed = true; err = read_err; }
                    }
                    cv.notify_all();
                    if (!ok) return;
                    first += count;
                }
            }
          } catch(const std::exception &e) {
              {std::lock_guard<std::mutex> lock(mu);failed=true;err=e.what();}
              cv.notify_all();
          } catch(...) {
              {std::lock_guard<std::mutex> lock(mu);failed=true;err="Engram read-ahead worker failed";}
              cv.notify_all();
          }
        });
    }
    // Waits until band `band`'s rows of Engram layer index `layer` are in.
    bool wait(int band, int layer, DeepSeek4StepTelemetry * telemetry) {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mu);
        const int target = layer * n_bands + band + 1;
        cv.wait(lock, [&] { return done >= target || failed; });
        if (telemetry) telemetry->engram_read_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t0).count());
        if (done < target) {
            std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
            return false;
        }
        return true;
    }
    std::vector<float> * buffer(int layer,size_t band) {
        return pinned?nullptr:layer_scoped?&layer_keys[(size_t)layer][band]:&keys[band];
    }
    std::shared_ptr<luce::deepseek4::SharedImmutableArray<float>> pinned_buffer(int layer,size_t band) {
        return pinned?pinned_keys[(size_t(layer)*size_t(n_bands)+band)%2]:nullptr;
    }
    size_t release_band(int layer,size_t band) {
        if(!layer_scoped)return 0;
        size_t bytes=0;
        if(pinned) {
            auto &key=pinned_keys[(size_t(layer)*size_t(n_bands)+band)%2];
            bytes=key?key->charged_bytes():0;key.reset();
        } else {
            auto & key=layer_keys[(size_t)layer][band];bytes=key.capacity()*sizeof(float);
            std::vector<float>().swap(key);
        }
        {std::lock_guard<std::mutex> lock(mu);GGML_ASSERT(consumed==layer*n_bands+(int)band);++consumed;}
        cv.notify_all();return bytes;
    }
    size_t release_consumed() {
        // Called only after every Engram layer/band has consumed its keys.
        // Joining also prevents freeing a buffer still owned by the reader.
        if (worker.joinable()) worker.join();
        size_t released = 0;
        for (auto & band : keys) {
            released += band.capacity() * sizeof(float);
            std::vector<float>().swap(band);
        }
        for(auto & layer:layer_keys)for(auto & band:layer) {released+=band.capacity()*sizeof(float);std::vector<float>().swap(band);}
        for(auto & owner:pinned_keys){if(owner)released+=owner->charged_bytes();owner.reset();}
        return released;
    }
    ~Impl() {
        {std::lock_guard<std::mutex> lock(mu);stop.store(true, std::memory_order_relaxed);}
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
};

DeepSeek4EngramReadAhead::DeepSeek4EngramReadAhead():impl_(std::make_unique<Impl>()){}
DeepSeek4EngramReadAhead::~DeepSeek4EngramReadAhead()=default;
void DeepSeek4EngramReadAhead::start(const DeepSeek4Weights&w,const DeepSeek4EngramTokens&before,
    const int32_t*tokens,int position,const std::vector<int>&bands,bool scoped,
    std::shared_ptr<luce::common::PinnedOwnerPool>metadata,Reservation reserve) {
    if(impl_->worker.joinable())throw std::logic_error("Engram reader already started");
    impl_->start(w,before,tokens,position,bands,scoped,std::move(metadata),std::move(reserve));
}
bool DeepSeek4EngramReadAhead::active()const{return !impl_->keys.empty();}
bool DeepSeek4EngramReadAhead::layer_scoped()const{return impl_->layer_scoped;}
bool DeepSeek4EngramReadAhead::wait(int band,int layer,DeepSeek4StepTelemetry*t){return impl_->wait(band,layer,t);}
std::vector<float>*DeepSeek4EngramReadAhead::buffer(int layer,size_t band){return impl_->buffer(layer,band);}
std::shared_ptr<luce::deepseek4::SharedImmutableArray<float>>DeepSeek4EngramReadAhead::pinned_buffer(int layer,size_t band){return impl_->pinned_buffer(layer,band);}
size_t DeepSeek4EngramReadAhead::release_band(int layer,size_t band){return impl_->release_band(layer,band);}
size_t DeepSeek4EngramReadAhead::release_consumed(){return impl_->release_consumed();}

} // namespace luce::common
