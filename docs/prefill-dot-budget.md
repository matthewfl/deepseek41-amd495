# Four fresh128K prompts: source-derived dot budget

For four fresh131072-token prompts, the actual checkpoint-free coordinator
stages131071 tokens/member in bands≤2048, then executes one ordinary target
step/member. Canonical capacity remains401408×4. This calculation counts useful
matrix/attention/indexer dot FLOPs (multiply+add=2), not all floating instructions,
DRAM bytes, actual tensor-core issue slots or measured throughput.

The source-derived prefix budget is **18.4164493125GF per prompt token**, or
**9.655523377152PF for all four prefixes**. Sustaining1600aggregate prompt tokens/s
would require29.4663189TF/s of these useful dots before scalar work, conversions,
selection, copies, I/O and scheduling. Using the current indexer's unmasked
score rectangle instead of causal-visible dots gives29.4870689TF/s, before
kernel padding/redundant calculations. These requirements are not measured rates.

| Component | GF/prompt token | Four-prefix PFLOPs | Useful TF/s at1600 |
|---|---:|---:|---:|
| Routed six-expert gate/up/down |8.593283520|4.505355430|13.749254|
| Attention Q-A/Q-B/KV/output-A/output-B |5.129222176|2.689189636|8.206755|
| Shared-expert gate/up/down |1.432213920|0.750892572|2.291542|
| Engram projections, layers1 and14 |0.629140800|0.329850972|1.006625|
| Routing linear projection |0.079567440|0.041716254|0.127308|
| HC pre-mix linear projections |0.040736040|0.021357417|0.065178|
| Compressor KV/gate projections |0.036699880|0.019241307|0.058720|
| Indexer query/head projections |0.032988533|0.017295492|0.052782|
| Indexer emitted-key projections |0.000327676|0.000171797|0.000524|
| Attention QK+PV, causal visible rows |1.558186432|0.816938448|2.493098|
| Indexer dots, causal visible rows |0.884082896|0.463514053|1.414533|
| **Total** |**18.416449313**|**9.655523377**|**29.466319**|

Replace only the last row with0.897051624GF/token for the current full index
score rectangle; candidate-block restrictions are applied AFTER score creation
in the exact path, so they do not reduce those dot products.

## Actual row schedule

A tiny CPU program includes the maintained `deepseek4_prefill_plan.h` and
`adaptive_prefill_policy.h`; its output is plan.csv. There are63 bands of2048
and one final2047 band, with no checkpoint and no decoder-induced512 cap.
Layer rows per member:

- Layers0–19:131071 full rows each.
- Layer20:126976 KV-only rows and4095 full rows. KV-only is a WHOLE-band test;
  the crossing penultimate band still performs its full attention/FFN work.
- Layers21–39:2559,2431,2303,2175,2047,1919,1791,1663,1535,1407,1279,1151,
  1023,895,767,639,511,383,255 full rows.
- Total full FFN layer-rows:2,652,248/member. Raw KV and source compressor
  projections remain charged in the layer20 KV-only prefix.

Both Engram layers1 and14 are before the causal cutoff: EACH performs its
full6144×25600 projection on all131071 prefix rows. Their combined prefix
cost0.6291408GF/prompt token cannot be obtained by halving an all-layer dense
proxy. The full-prefix dense/HC/projection total is7.3808964645GF/token,
versus approximately6.9747GF from the earlier half13.949GF shortcut.

Actual matrix descriptors: Q-A5120→1280; Q-B1280→32768; KV5120→512;
output-A eight4096→1024 groups; output-B8192→5120; shared5120→2304 gate/up
and2304→5120 down; routed uses the same shapes×6; router5120→384;
HC20480→24; index query1280→4096 and head weights5120→32;
index key512→128. Dimensions are read from prepared GGUF tensor headers.
Compressor weights exist only at KV sources2/8/14/20; gate is absent at ratio1.
Index sources are2/8/14/20/24/28/32/36. Rows and all per-layer bindings are
recorded in estimate.json, not inferred from uniformly averaging40 layers.

## Attention and indexer accounting

For query position t on a retained layer suffix beginning f, logical raw
visibility is min(128,t−f+1). Compressed visibility is floor((t+1)/ratio),
capped at512 for attention; layers0/1 have no compression. Attention useful
dots are4×64heads×512dims×the summed visible raw+selected rows. This includes
the model's raw and compressed branches separately, including ratio1 overlap.

Index ranking is omitted for the identity prefix: scoring starts at position
ratio×(512+1)−1. Each scored query's causal dot count is2×32heads×128dims×its
visible compressed rows. The actual score tensor covers the band's full
published compressed count (floor(band_end/ratio)); future entries are masked
after WMMA dot calculation. The second index count records this rectangular
unpadded workload. In exact mode candidate selection/masking does not bypass
the full score operator. Binary candidate scoring is disabled in this scope.

Closed-form floor/cap sums are checked against direct small-domain sums in the
calculator. The schedule comes from compiled C++ headers; no duplicated Python
cone implementation is used. The calculator explicitly separates semantic
causal visibility from the current operator's rectangle and kernel padding.

## Final one-token step and limits

Each final target step visits all40 layers. Useful per-member cost excluding
vocabulary: dense/HC13.949206528GF +routed16.9869312GF +attention3.221225472GF
+indexer6.979321856GF =41.136685056GF. Across four requests its amortized cost
is0.000313848GF/prompt token (about0.0017% of the prefix dot budget).
The full dense output-head reference5120×129280 would add1.3238272GF/request;
configured binary vocabulary executes bit-packed operations, so this reference
is reported separately rather than presented as actual BF16 FLOPs.

Excluded: normalization, RoPE, exp/softmax/ReLU/GLU, HC mixing/Sinkhorn and
Engram elementwise gates, sorting/top-k, quantization/dequantization, padding,
loads/stores, duplicate kernel work, host/Engram I/O and coordination. The
prefix budget is therefore a useful-dot requirement, NOT an exhaustive executed
FLOP total or a throughput ceiling. Expert formats change decode/issued work,
while the selected-six useful dot count remains fixed.

The measured BF16 library reference24.4TF/s square best and19.5–23.5TF/s
representative shapes is an empirical comparison, not a universal ceiling.
Required dot rate combines different kernels, precisions and padding; specialized
kernels or other arithmetic units may deliver different useful-dot throughput.
This budget explains why minor launch/weight-reuse changes alone cannot justify
1600TPS, without proving that target unattainable.

Reproduce header-only scheduling (serialize even CPU work if another GPU timing
is active), read prepared GGUF metadata using extract_prefill_dot_metadata.py,
then run estimate_prefill_dots.py with descriptors.json and plan.csv. No model
payload is read, no backend initialized and no GPU work executed. Evidence and
source hashes: docs/evidence/prefill-dot-budget/receipt.json.
