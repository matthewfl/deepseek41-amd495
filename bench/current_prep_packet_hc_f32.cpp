// Existing v4 PREP owner/cache fixture; backend F32 HC fusion cross-arm control.
#include "deepseek4/paged_target_feature_storage.h"
#define DS41_PREFILL_METADATA_OWNER_TEST 1
#define DS41_COHORT_GRAPH_FIXTURE 1
#include "../tests/runtime/prefill/random_target_fixture.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/adaptive_prefill_handoff.h"
#include <cstring>
#include <string>
#include <vector>
// Test-only OFF guard; underlying production graph source is unchanged.
static bool hc_reference_output_guard = true;
static int hc_eligible_calls = 0;
static ggml_status hc_guarded_compute(ggml_backend_t backend, ggml_cgraph *graph) {
  std::vector<std::pair<ggml_tensor*,int32_t>> saved;
  for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
    auto* mm=ggml_graph_node(graph,i);
    if(mm->op!=GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1]) continue;
    auto* w=mm->src[0]; auto* norm=mm->src[1];
    if(norm->op!=GGML_OP_RMS_NORM || !norm->src[0]) continue;
    const std::string name=w->name;
    const auto dot=name.find('.',4);
    bool digits=dot!=std::string::npos && dot>4;for(size_t j=4;digits&&j<dot;++j)digits=name[j]>='0'&&name[j]<='9';
    bool hc=name.rfind("blk.",0)==0 && digits && (name.substr(dot)==".hc_attn_fn.weight" || name.substr(dot)==".hc_ffn_fn.weight");
    if(!hc) continue;
    int32_t precision;std::memcpy(&precision,mm->op_params,sizeof(precision));
    if(w->type!=GGML_TYPE_F32 || norm->type!=GGML_TYPE_F32 || norm->src[0]->type!=GGML_TYPE_F32 || mm->type!=GGML_TYPE_F32 || precision!=GGML_PREC_DEFAULT || w->ne[0]!=20480 || w->ne[1]!=24 || norm->ne[0]!=20480 || norm->ne[1]!=2048 || mm->ne[0]!=24 || mm->ne[1]!=2048) throw std::runtime_error("exact HC fusion qualification metadata");
    if(norm->flags & GGML_TENSOR_FLAG_OUTPUT) throw std::runtime_error("HC norm unexpectedly OUTPUT");
    ++hc_eligible_calls;saved.push_back({norm,norm->flags});
    if(hc_reference_output_guard)ggml_set_output(norm);
  }
  ggml_status status;try {status=ggml_backend_graph_compute(backend,graph);}catch(...){for(auto &item:saved)item.first->flags=item.second;throw;}
  for(auto &item:saved)item.first->flags=item.second;
  return status;
}
#define ggml_backend_graph_compute hc_guarded_compute
#include "deepseek4/deepseek4_graph.cpp"
#undef ggml_backend_graph_compute
#include <fstream>
#include <random>
using namespace luce::common;
static constexpr int Rows = 2048, Pos = 129024, Context = 131072, History = 64512;
static constexpr size_t Cap = 16ull << 30;
static void need(bool v, const char *s) {
  if (!v)
    throw std::runtime_error(s);
}
static void hc_quality(const void *aa,const void *bb,size_t bytes,const char*name) {
 need(bytes%4==0,"F32 comparison bytes");double error=0,energy=0,maxerr=0,maxref=0;
 for(size_t i=0;i<bytes/4;++i){float a,b;std::memcpy(&a,(const char*)aa+i*4,4);std::memcpy(&b,(const char*)bb+i*4,4);need(std::isfinite(a)&&std::isfinite(b),"finite HC reassociation outputs");double z=double(a)-b;error+=z*z;energy+=double(a)*a;maxerr=std::max(maxerr,std::abs(z));maxref=std::max(maxref,std::abs(double(a)));}
 printf("HC_QUALITY %s words%zu NMSE%.12g maxabs%.12g maxref%.12g\n",name,bytes/4,error/std::max(energy,1e-30),maxerr,maxref);
 need(error/std::max(energy,1e-30)<=1e-7 && maxerr<=1e-3*std::max(1.,maxref),"full PREP HC reassociation limits");
}
static uint64_t hash(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  auto *b = (const uint8_t *)p;
  while (n--) {
    h ^= *b++;
    h *= 1099511628211ull;
  }
  return h;
}
struct Image {
  std::vector<ggml_tensor *> tensors;
  std::vector<std::vector<uint8_t>> bytes;
  void add(ggml_tensor *t) {
    if (!t)
      return;
    tensors.push_back(t);
    bytes.emplace_back(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.back().data(), 0, bytes.back().size());
  }
  void context(ggml_context *c) {
    for (auto *t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t))
      add(t);
  }
  void restore() const {
    for (size_t i = 0; i < tensors.size(); ++i)
      ggml_backend_tensor_set(tensors[i], bytes[i].data(), 0, bytes[i].size());
  }
  void quality() const {
    for(size_t i=0;i<tensors.size();++i){need(tensors[i]->type==GGML_TYPE_F32,"HC quality dtype");std::vector<uint8_t>b(bytes[i].size());ggml_backend_tensor_get(tensors[i],b.data(),0,b.size());hc_quality(bytes[i].data(),b.data(),b.size(),ggml_get_name(tensors[i]));}
  }
  void equal() const {
    for (size_t i = 0; i < tensors.size(); ++i) {
      std::vector<uint8_t> b(bytes[i].size());
      ggml_backend_tensor_get(tensors[i], b.data(), 0, b.size());
      need(b == bytes[i], ggml_get_name(tensors[i]));
    }
  }
};
static uint64_t weights_hash(ggml_context *c) {
  uint64_t h = 0;
  for (auto *t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    h ^= hash(b.data(), b.size());
    h = (h << 7) | (h >> 57);
  }
  return h;
}
static void metadata(DeepSeek4Weights &w, ggml_backend_t backend) {
  ds41_fixture::initialize_random_geometry(w, backend, 2);
  w.n_layer = 40;
  w.layers.resize(40);
  w.n_indexer_top_k = 512;
  w.rms_eps = 9.999999682655225e-21f;
  w.hc_eps = 9.999999974752427e-7f;
  w.n_hc_sinkhorn_iter = 20;
  w.rope_freq_base = 10000;
  w.compress_rope_freq_base = 160000;
  w.rope_scale_factor = 16;
  w.rope_orig_ctx = 65536;
  w.rope_yarn_beta_fast = 32;
  w.rope_yarn_beta_slow = 1;
  w.candidate_source_layer = 20;
  w.candidate_topk_blocks = 2048;
  w.candidate_block_size = 8;
  w.compress_ratios.assign(40, 1);
  w.compress_ratios[0] = w.compress_ratios[1] = 0;
  for (int i = 2; i < 20; ++i)
    w.compress_ratios[i] = 2;
  w.kv_source_layer_ids = {2, 8, 14, 20};
  w.index_source_layer_ids = {2, 8, 14, 20, 24, 28, 32, 36};
  w.kv_source_flags.assign(40, 0);
  w.index_source_flags.assign(40, 0);
  w.kv_src.resize(40);
  w.idx_src.resize(40);
  int kv = -1, idx = -1;
  for (int i = 0; i < 40; ++i) {
    if (std::find(w.kv_source_layer_ids.begin(), w.kv_source_layer_ids.end(), i) !=
        w.kv_source_layer_ids.end()) {
      kv = i;
      w.kv_source_flags[i] = 1;
    }
    if (std::find(w.index_source_layer_ids.begin(), w.index_source_layer_ids.end(), i) !=
        w.index_source_layer_ids.end()) {
      idx = i;
      w.index_source_flags[i] = 1;
    }
    const auto ratio = w.compress_ratios[i];
    w.kv_src[i] = ratio == 0 ? i : kv;
    w.idx_src[i] = ratio == 0 ? i : idx;
    need(ratio == 0 || (kv >= 0 && w.compress_ratios[kv] == ratio), "same-ratio KV source");
    need(ratio == 0 || (idx >= 0 && w.compress_ratios[idx] == ratio), "same-ratio index source");
    w.shared_comp_cache = w.shared_comp_cache || w.kv_src[i] != i;
  }
  need(w.shared_comp_cache && w.shared_index_topk, "production shared KV and selection policy");
  need(w.kv_src[0] == 0 && w.kv_src[1] == 1 && w.idx_src[1] == 1 && w.kv_src[8] == 8 && w.kv_src[9] == 8 &&
           w.idx_src[9] == 8,
       "loader source-map identities");
  need(ds4_committed_comp_rows(w, 65536) == 0, "shared cache query-relative commit frontier");
  w.ctx = ggml_init({16u << 20, nullptr, true});
  need(w.ctx, "weight metadata");
  auto t = [&](ggml_type ty, int a, int b = 1, int c = 1, const char *name = "weight") {
    auto *v = ggml_new_tensor_3d(w.ctx, ty, a, b, c);
    ggml_set_name(v, name);
    return v;
  };
  auto mx = [&](int a, int b) { return t(GGML_TYPE_MXFP8, a, b); };
  auto norm = [&](int n) { return t(GGML_TYPE_BF16, n, 1, 1, "norm"); };
  auto &L = w.layers[8];
  L.attn_norm = norm(5120);
  L.attn_q_a = mx(5120, 1280);
  L.attn_q_a_norm = norm(1280);
  L.attn_q_b = mx(1280, 32768);
  L.attn_kv = mx(5120, 512);
  L.attn_kv_a_norm = norm(512);
  L.attn_sinks = t(GGML_TYPE_F32, 64, 1, 1, "sinks");
  L.attn_output_a = mx(4096, 8192);
  L.attn_output_b = mx(8192, 5120);
  L.attn_compressor_kv = t(GGML_TYPE_BF16, 5120, 512);
  L.attn_compressor_gate = t(GGML_TYPE_BF16, 5120, 512);
  L.attn_compressor_norm = norm(512);
  L.indexer_attn_q_b = mx(1280, 4096);
  L.indexer_proj = t(GGML_TYPE_BF16, 5120, 32);
  L.indexer_k = t(GGML_TYPE_BF16, 512, 128);
  L.indexer_k_norm = norm(128);
  L.ffn_norm = norm(5120);
  L.ffn_gate_inp = t(GGML_TYPE_BF16, 5120, 6);
  L.ffn_gate_exps = t(GGML_TYPE_IQ2_XXS, 5120, 2304, 6);
  L.ffn_up_exps = t(GGML_TYPE_IQ2_XXS, 5120, 2304, 6);
  L.ffn_down_exps = t(GGML_TYPE_Q2_K, 2304, 5120, 6);
  L.ffn_gate_shexp = mx(5120, 2304);
  L.ffn_up_shexp = mx(5120, 2304);
  L.ffn_down_shexp = mx(2304, 5120);
  L.hc_attn_fn = t(GGML_TYPE_F32, 20480, 24, 1, "hc_fn");
  L.hc_attn_scale = t(GGML_TYPE_F32, 3, 1, 1, "hc_scale");
  L.hc_attn_base = t(GGML_TYPE_F32, 24, 1, 1, "hc_base");
  L.hc_ffn_fn = t(GGML_TYPE_F32, 20480, 24, 1, "hc_fn");
  L.hc_ffn_scale = t(GGML_TYPE_F32, 3, 1, 1, "hc_scale");
  L.hc_ffn_base = t(GGML_TYPE_F32, 24, 1, 1, "hc_base");
  ggml_set_name(L.attn_norm, "blk.8.attn_norm.weight");
  ggml_set_name(L.attn_q_a, "blk.8.attn_q_a.weight");
  ggml_set_name(L.attn_q_a_norm, "blk.8.attn_q_a_norm.weight");
  ggml_set_name(L.attn_q_b, "blk.8.attn_q_b.weight");
  ggml_set_name(L.attn_kv, "blk.8.attn_kv.weight");
  ggml_set_name(L.attn_kv_a_norm, "blk.8.attn_kv_a_norm.weight");
  ggml_set_name(L.attn_sinks, "blk.8.attn_sinks.weight");
  ggml_set_name(L.attn_output_a, "blk.8.attn_output_a.weight");
  ggml_set_name(L.attn_output_b, "blk.8.attn_output_b.weight");
  ggml_set_name(L.attn_compressor_kv, "blk.8.attn_compressor_kv.weight");
  ggml_set_name(L.attn_compressor_gate, "blk.8.attn_compressor_gate.weight");
  ggml_set_name(L.attn_compressor_norm, "blk.8.attn_compressor_norm.weight");
  ggml_set_name(L.indexer_attn_q_b, "blk.8.indexer.attn_q_b.weight");
  ggml_set_name(L.indexer_proj, "blk.8.indexer.proj.weight");
  ggml_set_name(L.indexer_k, "blk.8.indexer.attn_k.weight");
  ggml_set_name(L.indexer_k_norm, "blk.8.indexer.k_norm.weight");
  ggml_set_name(L.ffn_norm, "blk.8.ffn_norm.weight");
  ggml_set_name(L.ffn_gate_inp, "blk.8.ffn_gate_inp.weight");
  ggml_set_name(L.ffn_gate_exps, "blk.8.ffn_gate_exps.weight");
  ggml_set_name(L.ffn_up_exps, "blk.8.ffn_up_exps.weight");
  ggml_set_name(L.ffn_down_exps, "blk.8.ffn_down_exps.weight");
  ggml_set_name(L.ffn_gate_shexp, "blk.8.ffn_gate_shexp.weight");
  ggml_set_name(L.ffn_up_shexp, "blk.8.ffn_up_shexp.weight");
  ggml_set_name(L.ffn_down_shexp, "blk.8.ffn_down_shexp.weight");
  ggml_set_name(L.hc_attn_fn, "blk.8.hc_attn_fn.weight");
  ggml_set_name(L.hc_attn_scale, "blk.8.hc_attn_scale.weight");
  ggml_set_name(L.hc_attn_base, "blk.8.hc_attn_base.weight");
  ggml_set_name(L.hc_ffn_fn, "blk.8.hc_ffn_fn.weight");
  ggml_set_name(L.hc_ffn_scale, "blk.8.hc_ffn_scale.weight");
  ggml_set_name(L.hc_ffn_base, "blk.8.hc_ffn_base.weight");
  const auto common = L;
  for (int i = 0; i < 40; ++i) {
    w.layers[i] = common;
    if (i != 8) {
      auto &v = w.layers[i];
      v.attn_compressor_kv = v.attn_compressor_gate = v.attn_compressor_norm = nullptr;
      v.indexer_attn_q_b = v.indexer_proj = v.indexer_k = v.indexer_k_norm = nullptr;
    }
    auto &v = w.layers[i];
    v.adaptive_expert_pointers = t(GGML_TYPE_I64, 6, 6, 1, "pointers");
    v.adaptive_expert_formats = t(GGML_TYPE_I8, 6, 1, 1, "formats");
    v.adaptive_expert_usage = t(GGML_TYPE_I64, 12 + sizeof(ds41_sample_tail) / 8, 1, 1, "usage");
  }
  // Valid unused-layer descriptors alias the source weights; only 8 and 9 execute.
  for (int i : {2, 14, 20, 24, 28, 32, 36}) {
    auto &p = w.layers[i];
    p.attn_compressor_kv = common.attn_compressor_kv;
    p.attn_compressor_gate = common.attn_compressor_gate;
    p.attn_compressor_norm = common.attn_compressor_norm;
    p.indexer_attn_q_b = common.indexer_attn_q_b;
    p.indexer_proj = common.indexer_proj;
    p.indexer_k = common.indexer_k;
    p.indexer_k_norm = common.indexer_k_norm;
  }
  w.output_hc_fn = common.hc_attn_fn;
  w.output_hc_scale = common.hc_attn_scale;
  w.output_hc_base = common.hc_attn_base;
  w.out_norm = common.ffn_norm;
  w.output = mx(5120, 64);
  w.admitted_prefill_max_rows = Rows;
  w.admitted_prefill_cohort_members = 4;
  w.admitted_prefill_cohort_history = Context;
  w.admitted_prefill_cohort_member_rows = Rows;
  need(!w.layers[8].attn_compressor_ape && !w.layers[8].indexer_compressor_kv, "actual layer8 topology");
}
static void initialize_weights(DeepSeek4Weights &w) {
  std::mt19937 rng(63488);
  for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t)) {
    std::vector<uint8_t> b(ggml_nbytes(t), 0);
    const std::string name = t->name;
    if (t->type == GGML_TYPE_MXFP8) {
      std::vector<float> v(ggml_nelements(t));
      for (auto &f : v)
        f = float(int(rng() % 20001) - 10000) * .000001f;
      need(ggml_quantize_chunk(t->type, v.data(), b.data(), 0, t->ne[1] * t->ne[2], t->ne[0], nullptr) ==
               b.size(),
           "MXFP8 conversion");
      need(ggml_validate_row_data(t->type, b.data(), b.size()), "valid MXFP8");
    } else if (t->type == GGML_TYPE_BF16) {
      auto *d = (ggml_bf16_t *)b.data();
      for (size_t i = 0; i < b.size() / 2; ++i)
        d[i] = ggml_fp32_to_bf16(name.find("norm.weight") != std::string::npos
                                     ? 1.f
                                     : float(int(rng() % 20001) - 10000) * .000001f);
    } else if (t->type == GGML_TYPE_F32) {
      auto *d = (float *)b.data();
      for (size_t i = 0; i < b.size() / 4; ++i)
        d[i] = name.find("_scale.weight") != std::string::npos ? 1.f
               : name.find("_fn.weight") != std::string::npos ? float(int(rng() % 20001) - 10000) * .00000001f
                                                              : 0.f;
    } else if (t->type == GGML_TYPE_IQ2_XXS || t->type == GGML_TYPE_Q2_K) {
      for (auto &v : b)
        v = rng();
      const auto d = ggml_fp32_to_fp16(.0002f);
      for (size_t off = 0; off < b.size(); off += ggml_type_size(t->type)) {
        size_t p = t->type == GGML_TYPE_Q2_K ? off + ggml_type_size(t->type) - 4 : off;
        memcpy(b.data() + p, &d, 2);
        if (t->type == GGML_TYPE_Q2_K)
          memcpy(b.data() + p + 2, &d, 2);
      }
    }
    if (t->type == GGML_TYPE_MXFP8 || t->type == GGML_TYPE_BF16 ||
        name.find("_fn.weight") != std::string::npos || name.find("_scale.weight") != std::string::npos) {
      std::vector<float> decoded(ggml_nelements(t));
      if (t->type == GGML_TYPE_F32)
        memcpy(decoded.data(), b.data(), b.size());
      else
        ggml_get_type_traits(t->type)->to_float(b.data(), decoded.data(), decoded.size());
      double energy = 0;
      for (float f : decoded) {
        need(std::isfinite(f), "finite weight family");
        energy += double(f) * f;
      }
      need(energy > 0, "nonzero weight family");
      printf("WEIGHT_SIGNAL %s type%s bytes%zu energy%.12g\n", t->name, ggml_type_name(t->type), b.size(),
             energy);
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
  }
}
static void signal(ggml_tensor *t) {
  need(t->type == GGML_TYPE_F32, "signal F32");
  std::vector<float> v(ggml_nelements(t));
  ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
  double energy = 0;
  for (auto f : v) {
    need(std::isfinite(f), "finite PREP output");
    energy += double(f) * f;
  }
  need(energy > 0, "nonzero PREP output");
  printf("SIGNAL elements%zu energy%.12g\n", v.size(), energy);
}
static void seed_cache(const DeepSeek4Weights &w, DeepSeek4Cache &c) {
  for (auto *t = ggml_get_first_tensor(c.ctx); t; t = ggml_get_next_tensor(c.ctx, t)) {
    std::vector<uint8_t> b(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F16) {
      auto *d = (ggml_fp16_t *)b.data();
      for (size_t i = 0; i < b.size() / 2; ++i)
        d[i] = ggml_fp32_to_fp16(.02f * std::sin(double(i + 13) * .013) +
                                 .001f * std::cos(double(i / 512) * .007));
    } else {
      need(t->type == GGML_TYPE_F32, "cache state dtype");
      auto *d = (float *)b.data();
      for (size_t i = 0; i < b.size() / 4; ++i)
        d[i] = .001f * std::sin(double(i + 7) * .017);
    }
    ggml_backend_tensor_set(t, b.data(), 0, b.size());
  }
  for (int i = 0; i < w.n_layer; ++i) {
    auto &l = c.layers[i];
    l.n_comp = l.comp_kv ? Pos / int(w.compress_ratios[i]) : 0;
    l.n_index_comp = l.index_comp_kv ? l.n_comp : 0;
    l.swa_floor = Pos - 128;
  }
  need(c.layers[8].n_comp == History && c.layers[8].n_index_comp == History, "source8 seed history");
  c.cur_pos = Pos;
  c.prefill_mode = PrefillAttentionMode::Dense;
}
struct CacheImage {
  Image image;
  std::vector<std::array<int, 3>> counters;
  int pos;
  uint64_t generation;
  CacheImage(DeepSeek4Cache &c)
      : pos(c.cur_pos), generation(c.layer_range_cache->index_selection.generation) {
    image.context(c.ctx);
    image.add(c.layer_range_cache->index_selection.rows);
    for (auto &l : c.layers)
      counters.push_back({l.n_comp, l.n_index_comp, l.swa_floor});
  }
  void restore(DeepSeek4Cache &c) const {
    need(c.layer_range_cache->index_selection.generation == generation, "stable selection generation");
    image.restore();
    c.cur_pos = pos;
    for (size_t i = 0; i < counters.size(); ++i) {
      c.layers[i].n_comp = counters[i][0];
      c.layers[i].n_index_comp = counters[i][1];
      c.layers[i].swa_floor = counters[i][2];
    }
  }
  void equal(DeepSeek4Cache &c) const {
    image.equal();
    need(c.cur_pos == pos, "position exact");
    need(c.layer_range_cache->index_selection.generation == generation, "selection generation exact");
    for (size_t i = 0; i < counters.size(); ++i)
      need(c.layers[i].n_comp == counters[i][0] && c.layers[i].n_index_comp == counters[i][1] &&
               c.layers[i].swa_floor == counters[i][2],
           "cache counters exact");
  }
};
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    need(std::getenv("LUCE_DS41_HC_F32_RMS_DOT") && std::string(std::getenv("LUCE_DS41_HC_F32_RMS_DOT"))=="1","fusion optin fixed");
    need(std::getenv("DS41_PREP_PACKET_ALLOW_GPU"), "GPU execution requires reviewed explicit opt-in");
    auto backend = ggml_backend_cuda_init(0);
    need(backend, "backend");
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, Cap);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, 256u << 20);
    need(ggml_backend_cuda_set_workspace_provider(backend, provider), "workspace provider");
    bank->set_coverage(MandatoryWorkspaceBank::Required);
    setenv("LUCE_DS4_INDEXER_F16_Q", "0", 1);
    DeepSeek4Weights w;
    metadata(w, backend);
    DeepSeek4Cache sizing;
    need(deepseek4_define_cache(w, Context, sizing), "cache sizing descriptors");
    for (int i = 0; i < w.n_layer; ++i) {
      auto &l = sizing.layers[i];
      l.n_comp = l.comp_kv ? Pos / int(w.compress_ratios[i]) : 0;
      l.n_index_comp = l.index_comp_kv ? l.n_comp : 0;
      l.swa_floor = Pos - 128;
    }
    auto buft = ggml_backend_get_default_buffer_type(backend);
    DeepSeek4PrefillSizingInputs inputs;
    inputs.backend_capabilities = luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend));
    inputs.adaptive = true;
    inputs.selection_columns = Rows;
    size_t phase = 0;
    for (int arm : {0, 1}) {
      hc_reference_output_guard = arm == 0;
        hc_eligible_calls = 0;
      for (int layer : {8, 9}) {
        auto e = deepseek4_size_prefill_layer(w, sizing, layer, Pos, Rows, buft, inputs);
        size_t p = 0;
        for (const auto &x : {e.attention, e.hc_pre, e.hc_post}) {
          need(x.kernel_scratch.complete, "complete scratch sizing");
          p += x.arena_bytes + x.metadata_bytes + x.host_input_bytes + x.kernel_scratch.total_charge;
        }
        phase = std::max(phase, p);
        printf("SIZING arm%d layer%d attention%zu hcpre%zu hcpost%zu metadata%zu scratch%zu\n", arm, layer,
               e.attention.arena_bytes, e.hc_pre.arena_bytes, e.hc_post.arena_bytes,
               e.attention.metadata_bytes, e.attention.kernel_scratch.total_charge);
      }
    }
    setenv("LUCE_DS4_INDEXER_F16_Q", "0", 1);
    const size_t weightbytes = ggml_backend_alloc_ctx_tensors_from_buft_size(w.ctx, buft),
                 cachebytes = ggml_backend_alloc_ctx_tensors_from_buft_size(sizing.ctx, buft),
                 carrier = 2560ull * 10240 * 4, transports = size_t(Rows) * (20480 * 2 + 5120 + 24) * 4;
    size_t envelope = weightbytes + cachebytes + carrier + transports + phase + (512u << 20);
    printf("ENVELOPE weights%zu cache%zu selections%zu transports%zu phase%zu reserve536870912 total%zu "
           "cap%zu\n",
           weightbytes, cachebytes, carrier, transports, phase, envelope, Cap);
    need(envelope <= Cap, "fixture physical envelope exceeds cap; no payload allocated");
    quality_ggml_free(sizing.ctx);
    sizing.ctx = nullptr;
    DeepSeek4Cache c;
    w.buf = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
    need(w.buf, "weights");
    initialize_weights(w);
    need(create_deepseek4_cache(backend, w, Context, c, Rows), "cache allocation");
    seed_cache(w, c);
    need(ggml_nbytes(c.layer_range_cache->index_selection.rows) == carrier,
         "full candidate carrier allocation");
    ggml_backend_buffer_clear(c.layer_range_cache->index_selection.buf, 0);
    auto registry = luce::deepseek4::AdaptiveMixedRegistry::create_pinned(
        5120, 2304, 6, 256u << 20,
        [](int, int, auto &) -> std::shared_ptr<PinnedExpertStorage> {
          throw luce::deepseek4::AdaptiveMixedRegistry::CapacityDeferred("PREP-only compact fixture");
        },
        0, false, false);
    w.adaptive_runtime = registry;
    auto &L = w.layers[8];
    std::array<const void *, 3> bases = {L.ffn_gate_exps->data, L.ffn_up_exps->data, L.ffn_down_exps->data};
    std::vector<uint64_t> ptr(36, 0);
    for (int j = 0; j < 3; ++j) {
      auto *t = j == 0 ? L.ffn_gate_exps : j == 1 ? L.ffn_up_exps : L.ffn_down_exps;
      need(ggml_cuda_ds41_register_expert_pointers(t->data, t->nb[2], 6), "compact registry");
      for (int e = 0; e < 6; ++e)
        ptr[j * 6 + e] = (uintptr_t)t->data + e * t->nb[2];
    }
    auto ctx = ggml_init({(40 + 8) * ggml_tensor_overhead() + 4096, nullptr, true});
    need(ctx, "transport metadata");
    auto *global = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 40 * (12 + sizeof(ds41_sample_tail) / 8));
    auto *canonical = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 20480, Rows);
    auto *collapsed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120, Rows);
    auto *residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 20480, Rows);
    auto *split = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 24, Rows);
    std::vector<ggml_tensor *> journals;
    for (int i = 0; i < 40; ++i)
      journals.push_back(ggml_view_1d(ctx, global, 12 + sizeof(ds41_sample_tail) / 8,
                                      i * (12 + sizeof(ds41_sample_tail) / 8) * 8));
    auto *buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    need(buf, "transports");
    ggml_backend_buffer_clear(buf, 0);
    for (int i = 0; i < 40; ++i) {
      auto &l = w.layers[i];
      const uint8_t formats[6] = {16, 16, 16, 16, 16, 16};
      ggml_backend_tensor_set(l.adaptive_expert_pointers, ptr.data(), 0, 288);
      ggml_backend_tensor_set(l.adaptive_expert_formats, formats, 0, 6);
      registry->bind_layer(i, l.adaptive_expert_pointers->data, l.adaptive_expert_formats->data, ptr);
      registry->bind_prefill_publication(i, [bases](void *device, uint64_t epoch, hipStream_t stream) {
        const void *tables[3] = {device, (uintptr_t *)device + 6, (uintptr_t *)device + 12};
        return ggml_cuda_ds41_publish_expert_triple(bases.data(), tables, 6, epoch, stream);
      });
    }
    registry->bind_journal(global->data, 40, true);
    registry->initialize_paged_journal();
    registry->maintenance_state()->foreground = 1;
    auto stream = (hipStream_t)ggml_backend_cuda_get_stream(backend);
    registry->before_graph(stream);
    registry->after_graph(stream);
    need(hipStreamSynchronize(stream) == hipSuccess, "registry publication");
    auto permit = bank->try_begin_stager();
    need(bool(permit), "stager permit");
    auto generation = pinned_shared_owner<int>(registry->owner_metadata_pool(), 1);
    auto pinned = AdaptivePrefillPinnedStorage::create(registry->owner_metadata_pool(), bank, permit,
                                                       size_t(Rows) * 28 * 4);
    DeepSeek4LayerMajorBand band;
    band.mandatory_bank = bank;
    band.device_only_boundary = true;
    band.device_initial_hc_valid = true;
    band.device_residual = canonical;
    band.selection_columns = Rows;
    bind_adaptive_prefill_hc(band, pinned, Rows, 4, true);
    w.admitted_prefill_cohort_phase_arena_bytes = phase;
    band.phase_workspace = deepseek4_create_prefill_phase_workspace(backend, w, bank, generation, phase);
    c.layer_major_band = &band;
    size_t observed = 0;
    const auto observer = +[](ggml_backend_t, ggml_cgraph *g, int layer, int position, int rows) {
      printf("GRAPH layer%d position%d rows%d nodes%d\n", layer, position, rows, ggml_graph_n_nodes(g));
      for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        auto *t = ggml_graph_node(g, i);
        if (layer == 9)
          need(!(t->ne[0] == 67712 && t->ne[1] == Rows &&
                 (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16)),
               "shared consumer must not materialize dense causal mask");
        need(t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_DS41_PREFILL_CAPTURE, "no FFN op in PREP graph");
        printf("NODE %d %s %s %s %lld %lld %lld bytes%zu\n", i, t->name, ggml_op_name(t->op),
               ggml_type_name(t->type), (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
               ggml_nbytes(t));
      }
    };
    const uint64_t immutable = weights_hash(w.ctx);
    std::vector<int32_t> tokens(Rows);
    for (int i = 0; i < Rows; ++i)
      tokens[i] = i % 64;
    for (int layer : {8, 9}) {
      c.cur_pos = Pos;
      std::vector<float> initial(size_t(Rows) * 20480);
      for (size_t i = 0; i < initial.size(); ++i)
        initial[i] = .1f * std::sin(double(i + layer * 17) * .013);
      ggml_backend_tensor_set(canonical, initial.data(), 0, initial.size() * 4);
      bind_adaptive_prefill_hc(band, pinned, Rows, 4, true);
      for (size_t i = 0; i < band.pinned_staggered_pre_count; ++i)
        band.pinned_staggered_pre[i] = .2f + .03f * std::sin(double(i + layer) * .019);
      CacheImage before(c);
      Image inputs;
      inputs.add(canonical);
      inputs.add(global);
      std::fill_n(band.pinned_hc_split, band.pinned_hc_split_count, 0.f);
      std::vector<float> coeff(band.pinned_staggered_pre, band.pinned_staggered_pre + size_t(Rows) * 28);
      registry->prepare_model_admission(stream);
      auto snapshot = registry->prefill_layer_snapshot(layer, stream);
      band.preferred_version_lease = snapshot.lease;
      band.tentative_epoch_valid = true;
      band.tentative_epoch = snapshot.epoch;
      band.tentative_layer_journal = journals[layer];
      auto execute = [&](bool census, int arm, const char *phase_name) {
        hc_reference_output_guard = arm == 0;
        hc_eligible_calls = 0;
        ds41_test_prefill_attention_observer = census ? observer : nullptr;
        AdaptivePrefillLayerBoundary boundary;
        boundary.collapsed = collapsed;
        boundary.residual_hc = residual;
        boundary.split = split;
        boundary.journal = journals[layer];
        boundary.request_hash = 8877;
        boundary.layer = layer;
        boundary.position = Pos;
        boundary.rows = Rows;
        boundary.owner = generation;
        boundary.version_lease = snapshot.lease;
        for (auto *t : {collapsed, residual, split}) {
          std::vector<uint8_t> poison(ggml_nbytes(t), 0xff);
          ggml_backend_tensor_set(t, poison.data(), 0, poison.size());
        }
        ggml_backend_synchronize(backend); // Poison and previous work are outside packet timing.
        DeepSeek4StepTelemetry telemetry;
        auto t = std::chrono::steady_clock::now();
        need(deepseek4_prepare_adaptive_prefill_layer(backend, 0, w, c, nullptr, tokens.data(), boundary,
                                                      &telemetry),
             "PREP");
        ggml_backend_synchronize(backend);
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t)
                      .count();
        need(boundary.state == AdaptivePrefillLayerBoundary::State::Prepared && telemetry.ffn_compute_us == 0,
             "PREP no FFN");
        printf("PACKET layer%d census%d arm%d phase%s wall_us%lld attention_us%llu ffn_us%llu\n", layer,
               census, arm, phase_name, (long long)us, (unsigned long long)telemetry.attn_compute_us,
               (unsigned long long)telemetry.ffn_compute_us);
        need(hc_eligible_calls==2,"two eligible F32 HC pre graphs per packet");
        printf("HC_MATCH layer%d arm%d eligible%d referenceOUTPUT%d\n",layer,arm,hc_eligible_calls,int(hc_reference_output_guard));
        deepseek4_retire_adaptive_prefill_layer_graphs(backend, w, c, &boundary);
        need(c.layers[8].n_comp == 65536 && c.layers[8].n_index_comp == 65536, "source8 post-PREP frontier");
        ++observed;
      };
      execute(true, 0, "reference");
      for (auto *t : {collapsed, residual, split, canonical})
        signal(t);
      for (size_t i = 0; i < size_t(Rows) * 28; ++i)
        need(std::isfinite(band.pinned_staggered_pre[i]), "finite coefficients");
      CacheImage expected(c);
      Image output;
      output.add(collapsed);
      output.add(residual);
      output.add(split);
      output.add(canonical);
      Image exactglobal; exactglobal.add(global);
      std::vector<float> expectedcoeff(band.pinned_staggered_pre,
                                       band.pinned_staggered_pre + size_t(Rows) * 28);
      before.restore(c);
      inputs.restore();
      std::copy(coeff.begin(), coeff.end(), band.pinned_staggered_pre);
      execute(true, 1, "crossarm");
      expected.equal(c);
      output.quality(); exactglobal.equal();
      hc_quality(expectedcoeff.data(),band.pinned_staggered_pre,expectedcoeff.size()*4,"all pinned HC coefficients");
      {
        const int order[] = {0, 1, 1, 0, 0, 1, 1, 0};
        for (int n = 0; n < 8; ++n) {
          before.restore(c);
          inputs.restore();
          std::copy(coeff.begin(), coeff.end(), band.pinned_staggered_pre);
          execute(false, order[n], "ABBA2");
          expected.equal(c);
          output.quality(); exactglobal.equal();
          hc_quality(expectedcoeff.data(),band.pinned_staggered_pre,expectedcoeff.size()*4,"paired timing pinned HC coefficients");
        }
      }
      need(weights_hash(w.ctx) == immutable, "immutable weights and registry metadata");
      printf("PASS layer%d full state/output/carrier/coefficient comparison\n", layer);
      band.preferred_version_lease.reset();
      snapshot.lease.reset();
    }
    need(observed == 20,
         "exact twenty PREP calls: two numerical plus8 ABBA for each layer");
    ds41_test_prefill_attention_observer = nullptr;
    c.layer_major_band = nullptr;
    deepseek4_retire_prefill_phase_metadata(band.phase_workspace);
    band.phase_workspace.reset();
    band.pinned_hc_owner.reset();
    pinned.reset();
    generation.reset();
    permit = {};
    deepseek4_release_runtime_graphs(w);
    w.shared_hc_mirrors.reset();
    free_deepseek4_cache(c);
    w.adaptive_runtime.reset();
    registry.reset();
    for (auto p : bases)
      ggml_cuda_ds41_unregister_expert_pointers(p);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(w.buf);
    ggml_free(w.ctx);
    ggml_backend_cuda_trim_pool(backend);
    need(ggml_backend_cuda_clear_workspace_provider(0, provider), "clear provider");
    ggml_backend_free(backend);
    provider->context_destroyed();
    need(bank->snapshot().used == 0, "all physical tickets refunded");
    printf("ALL_CHECKS_PASS no_FFN packets20 HC_crossarm\n");
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
