// DeepSeek V4.1 Engram: addressing and the table read. The ggml apply and the
// init from loaded weights live in deepseek4_engram_apply.cpp so this file
// builds without ggml (the standalone test compiles it directly).
#include "deepseek4_engram.h"
#include "deepseek4_cpu_roctx.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <thread>
#include <stdexcept>
#include <new>

namespace luce::common {

// ── 1. addressing ─────────────────────────────────────────────────────────

bool DeepSeek4EngramHasher::init_raw(const std::vector<int> & layer_ids, int n_heads, int max_ngram,
                                     int32_t pad_id, std::vector<int32_t> token_map,
                                     std::vector<uint64_t> multipliers, std::vector<uint64_t> primes,
                                     std::vector<uint64_t> offsets, std::vector<uint64_t> rows,
                                     std::string * err) {
    immutable_owner_.reset();pinned_token_count_=pinned_bytes_=0;
    n_layers_ = 0;
    const int n_layers = (int) layer_ids.size();
    if (n_layers == 0) return true;
    if (n_heads <= 0 || max_ngram < 2 || max_ngram > DeepSeek4EngramHistory::kMaxTail + 1) {
        if (err) *err = "engram geometry out of range";
        return false;
    }
    const int cols = (max_ngram - 1) * n_heads;
    if (multipliers.size() != (size_t) n_layers * max_ngram ||
        primes.size() != (size_t) n_layers * cols ||
        offsets.size() != (size_t) n_layers * cols ||
        rows.size() != (size_t) n_layers || token_map.empty() || pad_id < 0) {
        if (err) *err = "engram hash constants do not match the geometry";
        return false;
    }
    for (uint64_t m : multipliers) {
        if ((m & 1) == 0) { if (err) *err = "engram multiplier is even"; return false; }
    }
    for (size_t l = 0; l < (size_t) n_layers; ++l) {
        uint64_t sum = 0;
        for (int c = 0; c < cols; ++c) {
            const uint64_t p = primes[l * cols + c];
            if (p < 2 || offsets[l * cols + c] != sum) {
                if (err) *err = "engram primes/offsets are not a running sum";
                return false;
            }
            sum += p;
        }
        if (sum != rows[l]) { if (err) *err = "engram rows != sum of primes"; return false; }
    }
    n_layers_ = n_layers;
    n_heads_ = n_heads;
    max_ngram_ = max_ngram;
    cols_ = cols;
    pad_id_ = pad_id;
    layer_ids_ = layer_ids;
    rows_ = std::move(rows);
    token_map_ = std::move(token_map);
    multipliers_ = std::move(multipliers);
    primes_ = std::move(primes);
    offsets_ = std::move(offsets);
    return true;
}

size_t DeepSeek4EngramHasher::immutable_storage_bytes()const{
    if(immutable_owner_)return pinned_bytes_;
    // Geometry has been validated before this startup-only API is used.
    size_t bytes=layer_ids_.size()*sizeof(int);
    bytes=(bytes+7)&~size_t(7);
    bytes+=(rows_.size()+multipliers_.size()+primes_.size()+offsets_.size())*sizeof(uint64_t);
    bytes+=token_map_.size()*sizeof(int32_t);return bytes;
}
void DeepSeek4EngramHasher::bind_immutable_storage(std::shared_ptr<void>owner,void*data,size_t bytes){
    if(immutable_owner_)throw std::logic_error("Engram immutable storage already bound");
    const size_t required=immutable_storage_bytes();
    if(!owner||!data||(uintptr_t(data)&7)||!n_layers_||bytes<required)throw std::invalid_argument("Engram immutable pinned storage");
    auto*cursor=static_cast<char*>(data);
    pinned_layer_ids_=reinterpret_cast<int*>(cursor);std::memcpy(cursor,layer_ids_.data(),layer_ids_.size()*sizeof(int));cursor+=layer_ids_.size()*sizeof(int);
    cursor=reinterpret_cast<char*>((uintptr_t(cursor)+7)&~uintptr_t(7));
    auto copy64=[&](const auto&source){auto*result=reinterpret_cast<uint64_t*>(cursor);const size_t count=source.size()*sizeof(uint64_t);std::memcpy(cursor,source.data(),count);cursor+=count;return result;};
    pinned_rows_=copy64(rows_);pinned_multipliers_=copy64(multipliers_);pinned_primes_=copy64(primes_);pinned_offsets_=copy64(offsets_);
    pinned_token_map_=reinterpret_cast<int32_t*>(cursor);pinned_token_count_=token_map_.size();std::memcpy(cursor,token_map_.data(),token_map_.size()*sizeof(int32_t));
    pinned_bytes_=required;immutable_owner_=std::move(owner);
    std::vector<int>().swap(layer_ids_);std::vector<int32_t>().swap(token_map_);
    std::vector<uint64_t>().swap(rows_);std::vector<uint64_t>().swap(multipliers_);std::vector<uint64_t>().swap(primes_);std::vector<uint64_t>().swap(offsets_);
}

int DeepSeek4EngramHasher::layer_index(int il) const {
    for (int i = 0; i < n_layers_; ++i) if (layer_id(i) == il) return i;
    return -1;
}

void DeepSeek4EngramHasher::hash(DeepSeek4EngramHistory & history,
                                 const int32_t * tokens, const uint8_t * dead, size_t count,
                                 uint32_t * out) const {
    const int n = max_ngram_;
    uint32_t ids[DeepSeek4EngramHistory::kMaxTail + 1];
    for (size_t i = 0; i < count; ++i) {
        const int32_t current = (dead && dead[i]) ? DeepSeek4EngramHistory::kDead
                                                  : compress(tokens[i]);
        // A dead slot blocks every longer n-gram that would cross it.
        bool blocked = false;
        for (int j = 0; j < n; ++j) {
            const int32_t id = j == 0 ? current : history.tail[j - 1];
            blocked = blocked || id == DeepSeek4EngramHistory::kDead;
            ids[j] = blocked ? (uint32_t) pad_id_ : (uint32_t) id;
        }
        for (int l = 0; l < n_layers_; ++l) {
            const uint64_t * mult = (immutable_owner_?pinned_multipliers_:multipliers_.data())+(size_t)l*n;
            const uint64_t * prime = (immutable_owner_?pinned_primes_:primes_.data())+(size_t)l*cols_;
            const uint64_t * off = (immutable_owner_?pinned_offsets_:offsets_.data())+(size_t)l*cols_;
            uint64_t h = (uint64_t) ids[0] * mult[0];
            for (int j = 1; j < n; ++j) {
                h ^= (uint64_t) ids[j] * mult[j];
                for (int head = 0; head < n_heads_; ++head) {
                    const int col = (j - 1) * n_heads_ + head;
                    *out++ = (uint32_t) (h % prime[col] + off[col]);
                }
            }
        }
        for (int j = n - 2; j > 0; --j) history.tail[j] = history.tail[j - 1];
        history.tail[0] = current;
    }
}

// ── 2. the table read ─────────────────────────────────────────────────────

static inline float e4m3_to_float(uint8_t b) {
    const int exponent = (b >> 3) & 15, mantissa = b & 7;
    const float v = exponent ? std::ldexp((float) (8 + mantissa), exponent - 10)
                             : std::ldexp((float) mantissa, -9);
    return (b & 0x80) ? -v : v;
}

float deepseek4_engram_decode_value(uint8_t e4m3, uint8_t e8m0) {
    float v = std::ldexp(e4m3_to_float(e4m3), (int) e8m0 - 127);
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;   // RNE to bf16
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

bool DeepSeek4EngramTable::open(const std::string & path, uint64_t offset, uint64_t rows,
                                std::string * err) {
    close();
    if (!file_.open(path, /*direct=*/false, err)) {
        if (err) *err = "engram table: " + *err;
        return false;
    }
    if (offset > file_.size() || rows > (file_.size() - offset) / (uint64_t) kRowBytes) {
        file_.close();
        if (err) *err = "engram table: offset/rows exceed the file";
        return false;
    }
    offset_ = offset; rows_ = rows;
    return true;
}

void DeepSeek4EngramTable::close() {
    file_.close();
    offset_ = 0; rows_ = 0;
}

namespace {
struct RowRequest { uint32_t row, slot; };

bool decode_row(const uint8_t * raw, float * out) {
    // Exact table of the existing E4M3/E8M0 -> RNE-bf16 decoder. This removes
    // two ldexp calls per value without changing the model representation.
    static const auto values = [] {
        std::array<float, 256 * 256> lut{};
        for (int scale = 0; scale < 255; ++scale) {
            for (int code = 0; code < 256; ++code) {
                if ((code & 127) != 127) {
                    lut[(scale << 8) | code] = deepseek4_engram_decode_value(code, scale);
                }
            }
        }
        return lut;
    }();
    for (int j = 0; j < DeepSeek4EngramTable::kDim; ++j) {
        const uint8_t code = raw[j], scale = raw[DeepSeek4EngramTable::kDim + j / 32];
        if ((code & 127) == 127 || scale == 255) { errno = EDOM; return false; }   // NaN codes
        out[j] = values[((unsigned) scale << 8) | code];
    }
    return true;
}
}  // namespace

namespace {
size_t scratch_layout(size_t tokens,size_t layers,size_t cols,void*base,DeepSeek4EngramReadScratch*out){
    if(!tokens||tokens>64||!layers||layers>8||!cols||cols>64)throw std::invalid_argument("Engram scratch geometry");
    const size_t rows=tokens*cols;size_t offset=0;
    auto take=[&](size_t bytes,size_t alignment){offset=(offset+alignment-1)/alignment*alignment;void*p=base?static_cast<char*>(base)+offset:nullptr;offset+=bytes;return p;};
    auto*ids=static_cast<uint32_t*>(take(rows*layers*4,alignof(uint32_t)));
    auto*layer_ids=static_cast<uint32_t*>(take(rows*4,alignof(uint32_t)));
    auto*index=static_cast<uint32_t*>(take(rows*4,alignof(uint32_t)));
    auto*requests=static_cast<DeepSeek4EngramReadScratch::RowRequest*>(take(rows*sizeof(DeepSeek4EngramReadScratch::RowRequest),alignof(DeepSeek4EngramReadScratch::RowRequest)));
    auto*reads=static_cast<ReadOnlyFile::ReadRequest*>(take(rows*sizeof(ReadOnlyFile::ReadRequest),alignof(ReadOnlyFile::ReadRequest)));
    auto*raw=static_cast<uint8_t*>(take(rows*DeepSeek4EngramTable::kRowBytes,1));
    auto*lut=static_cast<float*>(take(256*256*sizeof(float),alignof(float)));
    auto*batch=static_cast<BatchReadScratch*>(take(sizeof(BatchReadScratch),alignof(BatchReadScratch)));
    void*batchspan=take(BatchReadScratch::required_bytes(),4096);
    if(out){out->ids=ids;out->layer_ids=layer_ids;out->raw_index=index;out->requests=requests;out->reads=reads;out->raw_rows=raw;out->decode_lut=lut;out->batch=batch;
       (void)batchspan;}
    return offset;
}
}
size_t DeepSeek4EngramReadScratch::required_bytes(size_t tokens,size_t layers,size_t cols){return scratch_layout(tokens,layers,cols,nullptr,nullptr);}
DeepSeek4EngramReadScratch::DeepSeek4EngramReadScratch(std::shared_ptr<void>owner,void*data,size_t bytes,size_t tokens,size_t layer_count,size_t column_count)
    :max_tokens(tokens),layers(layer_count),cols(column_count),max_rows(tokens*column_count),owner_(std::move(owner)){
    if(!owner_||!data||(uintptr_t(data)&4095)||bytes<required_bytes(tokens,layers,cols))throw std::invalid_argument("Engram scratch requires admitted aligned span");
    scratch_layout(tokens,layers,cols,data,this);
    for(int scale=0;scale<256;++scale)for(int code=0;code<256;++code)
        decode_lut[(scale<<8)|code]=(scale!=255&&(code&127)!=127)?deepseek4_engram_decode_value(code,scale):0;
    const uintptr_t after_control=reinterpret_cast<uintptr_t>(batch)+sizeof(BatchReadScratch);
    auto*span=reinterpret_cast<void*>((after_control+4095)&~uintptr_t(4095));
    new(batch)BatchReadScratch(owner_,span,BatchReadScratch::required_bytes());
}
DeepSeek4EngramReadScratch::~DeepSeek4EngramReadScratch(){if(batch)batch->~BatchReadScratch();}

bool DeepSeek4EngramTable::read(const uint32_t*ids,size_t count,float*out,int threads)const{return read(ids,count,out,threads,nullptr);}
bool DeepSeek4EngramTable::read(const uint32_t * row_ids, size_t count, float * out, int threads, DeepSeek4EngramReadScratch * scratch) const {
    if (!file_.is_open()) { errno = EBADF; return false; }
    if (scratch && count > scratch->max_rows) { errno=E2BIG; return false; }
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] >= rows_) { errno = EINVAL; return false; }
    }
    if (count == 0) return true;
    if(scratch){
        auto&s=*scratch;if(count>s.max_rows){errno=E2BIG;return false;}
        for(size_t i=0;i<count;++i)s.requests[i]={row_ids[i],uint32_t(i)};
        std::sort(s.requests,s.requests+count,[](const auto&a,const auto&b){return a.row<b.row;});
        size_t unique=0;
        for(size_t i=0;i<count;++i){if(i==0||s.requests[i].row!=s.requests[i-1].row){
            s.reads[unique]={offset_+uint64_t(s.requests[i].row)*kRowBytes,s.raw_rows+unique*kRowBytes,kRowBytes};++unique;}
            s.raw_index[i]=uint32_t(unique-1);}
        if(!file_.read_batch(s.reads,unique,256,s.batch))return false;
        for(size_t i=0;i<count;++i){auto*dst=out+size_t(s.requests[i].slot)*kDim;const auto*raw=s.raw_rows+size_t(s.raw_index[i])*kRowBytes;
            for(int j=0;j<kDim;++j){const unsigned code=raw[j],scale=raw[kDim+j/32];if((code&127)==127||scale==255){errno=EDOM;return false;}dst[j]=s.decode_lut[(scale<<8)|code];}}
        return true;
    }
    std::vector<RowRequest> req(count);
    for (size_t i = 0; i < count; ++i) req[i] = { row_ids[i], (uint32_t) i };
    std::sort(req.begin(), req.end(), [](const RowRequest & a, const RowRequest & b) { return a.row < b.row; });

    const char * async_env=std::getenv("LUCE_DS41_ENGRAM_URING");
    const bool async=async_env && std::strcmp(async_env,"1")==0 && count>=256;
    std::vector<uint8_t> raw_rows;
    std::vector<uint32_t> raw_index;
    if(async){
        // Bound staging independently of context length (10K numerical bands).
        if(count>262144 || !ReadOnlyFile::batch_reads_supported()){errno=count>262144?E2BIG:ENOTSUP;return false;}
        size_t unique=0;for(size_t i=0;i<count;++i)unique+=i==0 || req[i].row!=req[i-1].row;
        raw_rows.resize(unique*kRowBytes);raw_index.resize(count);
        std::vector<ReadOnlyFile::ReadRequest> reads;reads.reserve(unique);
        for(size_t i=0;i<count;++i){
            if(i==0 || req[i].row!=req[i-1].row)reads.push_back({offset_+uint64_t(req[i].row)*kRowBytes,raw_rows.data()+reads.size()*kRowBytes,kRowBytes});
            raw_index[i]=(uint32_t)reads.size()-1;
        }
        if(!file_.read_batch(reads.data(),reads.size(),256))return false;
    }

    // Decode reads 24 independently addressed rows per table. Allow bounded
    // I/O parallelism there as well; bulk-prefill policy remains unchanged.
    static const int decode_readers = [] {
        const char * v = std::getenv("LUCE_DS41_ENGRAM_DECODE_READERS");
        if (!v || !*v) return 1;
        char * end = nullptr;
        const long n = std::strtol(v, &end, 10);
        return end && !*end && n >= 1 && n <= 8 ? (int) n : 1;
    }();
    static const int prefill_readers = [] {
        const char * v=std::getenv("LUCE_DS41_ENGRAM_PREFILL_READERS");
        if(!v || !*v)return 0;
        char * end=nullptr;const long n=std::strtol(v,&end,10);
        return end && !*end && n>=1 && n<=32 ? (int)n : 0;
    }();
    const int n_workers = count >= 256 ? (prefill_readers ? prefill_readers : std::max(1, threads))
        : std::min<int>((int) count, decode_readers);
    std::vector<int> errs((size_t) n_workers, 0);
    auto part = [&](int p) {
        const size_t begin = count * (size_t) p / (size_t) n_workers;
        const size_t end = count * (size_t) (p + 1) / (size_t) n_workers;
        uint8_t raw[kRowBytes];
        const float * previous = nullptr;
        for (size_t i = begin; i < end; ++i) {
            float * dst = out + (size_t) req[i].slot * kDim;
            if (i > begin && req[i].row == req[i - 1].row) {
                std::memcpy(dst, previous, kDim * sizeof(float));
            } else {
                const uint8_t * bytes=async ? raw_rows.data()+size_t(raw_index[i])*kRowBytes : raw;
                if ((!async && !file_.read_at(offset_ + (uint64_t) req[i].row * kRowBytes, raw, kRowBytes)) ||
                    !decode_row(bytes, dst)) {
                    errs[(size_t) p] = errno ? errno : EIO;
                    return;
                }
                previous = dst;
            }
        }
    };
    if (n_workers == 1) {
        part(0);
    } else {
        std::vector<std::thread> pool;
        for (int p = 1; p < n_workers; ++p) pool.emplace_back(part, p);
        part(0);
        for (auto & t : pool) t.join();
    }
    for (int e : errs) if (e) { errno = e; return false; }
    return true;
}


void DeepSeek4EngramTable::prefetch(const uint32_t * row_ids, size_t count) const {
    static const bool disabled = [] {
        const char * value = std::getenv("LUCE_DS41_ENGRAM_NO_PREFETCH");
        return value && *value && std::strcmp(value, "0") != 0;
    }();
    if (disabled || !file_.is_open()) return;
    for (size_t i = 0; i < count; ++i) {
        if (row_ids[i] < rows_) file_.advise_willneed(offset_ + (uint64_t) row_ids[i] * kRowBytes, kRowBytes);
    }
}

// ── host-side runtime ─────────────────────────────────────────────────────

// Row ids of `count` tokens at first_pos.., [count][n_layers][cols], hashed in
// the context `ctx` holds before first_pos.
bool DeepSeek4EngramRuntime::row_ids(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                     int first_pos, size_t count, std::vector<uint32_t> & ids,
                                     std::string * err) const {
    if (first_pos < 0) { if (err) *err = "engram: negative position"; return false; }
    // The tokens before first_pos, most recent first; a position before the
    // start of the sequence carries no token.
    DeepSeek4EngramHistory history;
    for (int j = 0; j < hasher_.max_ngram() - 1; ++j) {
        const int p = first_pos - 1 - j;
        if (p < 0) break;
        const int32_t t = ctx.at(p);
        if (t < 0) {
            if (err) *err = "engram: the n-gram context before position " + std::to_string(first_pos) +
                            " is not known";
            return false;
        }
        history.tail[j] = hasher_.compress(t);
    }
    ids.resize(count * (size_t) hasher_.n_layers() * (size_t) hasher_.cols());
    hasher_.hash(history, tokens, nullptr, count, ids.data());
    return true;
}

void DeepSeek4EngramRuntime::prefetch(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                      int first_pos, size_t count) const {
    std::vector<uint32_t> ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, nullptr)) return;
    const size_t cols = (size_t) hasher_.cols();
    for (size_t t = 0; t < count; ++t) {
        for (int l = 0; l < hasher_.n_layers(); ++l) {
            tables_[(size_t) l].prefetch(&ids[(t * (size_t) hasher_.n_layers() + (size_t) l) * cols], cols);
        }
    }
}

bool DeepSeek4EngramRuntime::prepare(DeepSeek4EngramTokens & ctx, const int32_t * tokens, int first_pos,
                                     size_t count, float * keys, std::string * err) const {
    const auto io_start = std::chrono::steady_clock::now();
    const int n_layers = hasher_.n_layers();
    const size_t cols = (size_t) hasher_.cols();
    std::vector<uint32_t> ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, err)) return false;
    for (size_t t = 0; t < count; ++t) ctx.put(first_pos + (int) t, tokens[t]);

    const auto hash_end = std::chrono::steady_clock::now();
    // Split the rows per layer and start every read before waiting on any.
    std::vector<std::vector<uint32_t>> layer_ids((size_t) n_layers);
    for (int l = 0; l < n_layers; ++l) {
        split_layer_ids(ids, count, l, layer_ids[(size_t) l]);
        tables_[(size_t) l].prefetch(layer_ids[(size_t) l].data(), count * cols);
    }
    const auto prefetch_end = std::chrono::steady_clock::now();
    for (int l = 0; l < n_layers; ++l) {
        if (!read_layer_rows(l, layer_ids[(size_t) l], keys + (size_t) l * count * key_floats(), err)) {
            return false;
        }
    }
    const char * timing = std::getenv("LUCE_DS4_TIMING");
    if (count > 128 && timing && *timing && std::strcmp(timing, "0") != 0) {
        const auto read_end = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "[ds41-engram-io] tokens=%zu rows=%zu hash_ms=%.3f prefetch_ms=%.3f read_ms=%.3f\n",
                     count, ids.size(), ms(io_start, hash_end),
                     ms(hash_end, prefetch_end), ms(prefetch_end, read_end));
    }
    return true;
}

bool DeepSeek4EngramRuntime::read_layer(const DeepSeek4EngramTokens&ctx,const int32_t*tokens,int first_pos,size_t count,int layer,float*keys,std::string*err)const{return read_layer(ctx,tokens,first_pos,count,layer,keys,err,nullptr);}
bool DeepSeek4EngramRuntime::read_layer(const DeepSeek4EngramTokens & ctx, const int32_t * tokens,
                                        int first_pos, size_t count, int layer, float * keys,
                                        std::string * err, DeepSeek4EngramReadScratch * scratch) const {
    if (layer < 0 || layer >= hasher_.n_layers()) {
        if (err) *err = "engram: no such Engram layer";
        return false;
    }
    auto trace_metadata = deepseek4_cpu_roctx_metadata(layer_id(layer));
    trace_metadata.tokens = count <= INT32_MAX ? int(count) : -1;
    const size_t width = key_floats();
    if (width && count <= size_t(INT64_MAX) / sizeof(float) / width)
        trace_metadata.bytes = int64_t(count * width * sizeof(float));
    DeepSeek4CpuRoctxRange read_range("ds4.engram.read_layer", trace_metadata);
    if(scratch){
        auto&s=*scratch;if(first_pos<0||count>s.max_tokens||size_t(hasher_.n_layers())!=s.layers||size_t(hasher_.cols())!=s.cols){if(err)*err="Engram admitted scratch geometry mismatch";return false;}
        DeepSeek4EngramHistory history;
        for(int j=0;j<hasher_.max_ngram()-1;++j){const int p=first_pos-1-j;if(p<0)break;const int32_t t=ctx.at(p);
            if(t<0){if(err)*err="Engram prior history unavailable";return false;}history.tail[j]=hasher_.compress(t);}
        hasher_.hash(history,tokens,nullptr,count,s.ids);
        for(size_t t=0;t<count;++t)std::memcpy(s.layer_ids+t*s.cols,s.ids+(t*s.layers+size_t(layer))*s.cols,s.cols*sizeof(uint32_t));
        if(!tables_[size_t(layer)].read(s.layer_ids,count*s.cols,keys,1,&s)){if(err)*err="Engram admitted batch read failed";return false;}
        // Apply the same optional exact-F16 validation and accounting as the
        // ordinary read path below; a raw-span variant avoids vector ownership.
        const char*exact=std::getenv("LUCE_DS41_ENGRAM_F16_LT");
        if(exact&&exact[0]=='1')for(size_t i=0;i<count*key_floats();++i){uint32_t bits;std::memcpy(&bits,keys+i,4);const uint32_t mag=bits&0x7fffffffU;
            bool ok=mag==0||(mag>=0x38800000U&&mag<=0x477fe000U);
            if(mag>=0x33800000U&&mag<0x38800000U){const unsigned shift=126-(mag>>23);ok=(((mag&0x7fffffU)|0x800000U)&((1U<<shift)-1))==0;}
            if(!ok){if(err)*err="Engram admitted keys not exactly F16 representable";return false;}}
        rows_read_.fetch_add(count*s.cols,std::memory_order_relaxed);
        return true;
    }
    std::vector<uint32_t> ids, layer_ids;
    if (!row_ids(ctx, tokens, first_pos, count, ids, err)) return false;
    split_layer_ids(ids, count, layer, layer_ids);
    tables_[(size_t) layer].prefetch(layer_ids.data(), layer_ids.size());
    return read_layer_rows(layer, layer_ids, keys, err);
}

// The row ids of Engram layer index `layer` out of row_ids()' [count][n_layers][cols].
void DeepSeek4EngramRuntime::split_layer_ids(const std::vector<uint32_t> & ids, size_t count, int layer,
                                             std::vector<uint32_t> & out) const {
    const size_t cols = (size_t) hasher_.cols();
    const size_t n_layers = (size_t) hasher_.n_layers();
    out.resize(count * cols);
    for (size_t t = 0; t < count; ++t) {
        std::memcpy(&out[t * cols], &ids[(t * n_layers + (size_t) layer) * cols], cols * sizeof(uint32_t));
    }
}

bool DeepSeek4EngramRuntime::read_layer_rows(int layer, const std::vector<uint32_t> & layer_ids,
                                             float * dst, std::string * err) const {
    const auto read_start=std::chrono::steady_clock::now();
    if (!tables_[(size_t) layer].read(layer_ids.data(), layer_ids.size(), dst, threads_)) {
        if (err) *err = std::string("engram: table read failed for layer ") +
                        std::to_string(hasher_.layer_id(layer)) + ": " + std::strerror(errno);
        return false;
    }
    const auto read_end=std::chrono::steady_clock::now();
    const char * exact_half = std::getenv("LUCE_DS41_ENGRAM_F16_LT");
    if (exact_half && exact_half[0]=='1') {
        // The decoder returns BF16-valued F32. Check exact F16 range/granularity
        // for every consumed value before any graph casts its keys to F16.
        for (size_t i=0;i<layer_ids.size()*DeepSeek4EngramTable::kDim;++i) {
            uint32_t bits;std::memcpy(&bits,dst+i,4);const uint32_t mag=bits&0x7fffffffu;
            bool exact=mag==0;
            if (mag>=0x38800000u && mag<=0x477fe000u) exact=true;
            else if(mag>=0x33800000u && mag<0x38800000u) {
                const unsigned shift=126-(mag>>23);
                exact=(((mag&0x7fffffu)|0x800000u)&((1u<<shift)-1))==0;
            }
            if(!exact){if(err)*err="engram: F16-LT requires exactly representable keys; disable LUCE_DS41_ENGRAM_F16_LT";return false;}
        }
    }
    const char * trace=std::getenv("LUCE_DS41_ENGRAM_TRACE_IO");
    if(trace && trace[0]=='1' && layer_ids.size()>=256) {
        const double read_ms=std::chrono::duration<double,std::milli>(read_end-read_start).count();
        const double validation_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-read_end).count();
        std::fprintf(stderr,"[ds41-engram-read] layer=%d rows=%zu table_ms=%.3f validation_ms=%.3f\n",hasher_.layer_id(layer),layer_ids.size(),read_ms,validation_ms);
    }
    rows_read_.fetch_add(layer_ids.size(), std::memory_order_relaxed);
    return true;
}

}  // namespace luce::common
