# Actual128K routed-FFN byte/rate estimate

Analytic software-payload model grounded in actual route counts and current source. This is a useful `TPS × bytes/token` estimate, NOT measured DDR traffic, whole-model bytes or proof of bandwidth saturation. No GPU/build/full-trace processing. Parent supplies full-run1350.421419s/388.240287TPS for524288fresh tokens; routed GU/down/native kernel-family duration468.767746748s. Initial committed journal counts are0; final63,654,890 routes,17,118,883native,46,536,007compact (native26.8933%). These counters include final decode: four full40-layer/top6 decode rows would contribute at most960routes,0.00151% of total; exact bulk-only split is unavailable. Dividing observations by6 is a token-layer equivalent, NOT assuming40FFNlayers for every prompt token.

## Result and direct TPS multiplication

|Model (N128 weight amortization)|Routed bytes over run|MB/fresh prompt token|Bytes×388.240287TPS|Divided by468.767747s routed family|
|---|---:|---:|---:|---:|
|Operands read once per route|11.006TB|20.992MB|8.150GB/s|23.478GB/s|
|Source-retiled operand proxy|39.837TB|75.983MB|29.500GB/s|84.982GB/s|

For example, `388.240287 tokens/s ×75.9830479 MB/token =29.4996804 GB/s` of this routed-FFN logical payload. The latter active-normalized rate is34.64% of the measured245.314GB/s streaming reference; whole-time rate is12.03%. These are denominator/traffic-model comparisons, NOT GPU DDR utilization percentages. Some included prep/combine operations fall outside the routed-family duration, so its normalization is a proxy rather than that family's measured load/store bandwidth. SharedFFN/dense/attention/Engram must be added separately, without duplicated operands, to estimate the whole model.

## Source arithmetic

D5120,H2304,top6. Compact IQ2 GU66B/block256 →6,082,560B/expert; Q2_K down84B/block256 →3,870,720B; total9,953,280B. Native FP4 codes+one byte scale per32 have17/32B/weight: GU12,533,760B/down6,266,880B/total18,800,640B. `mmb-ds41-bulk.cuh:81–113` fuses native GU with BM64; paired compact BIG uses BM128 (`:202–206`), SMALL BM64 (`:212`). Thus BF16 GU input is read per route through18compact BIG or36native/compact SMALL M tiles. Down compact BM128→40 M tiles; native BM64→80 (`:52–78,225–229`). N128 BIG/N64 SMALL controls weight amortization across queries, independently of M. GU hidden is one BF16 value; routed output is F32; no F32 GU intermediate exists.

|Component|Logical TB|Assumption|
|---|---:|---|
|Encoded weights|6.133|Each complete128 useful routes amortizes one full expert read|
|GU BF16 input reads|14.888|18compact/36native output tiles; assumes compact BIG|
|GU BF16 hidden write|0.293|2H bytes/route|
|Down BF16 hidden reads|14.888|40compact/80native output tiles|
|Routed F32 output write|1.304|4D/route|
|Combine routed F32 read|1.304|4D/route|
|Native hidden quant read+write|0.158|4H/native route, existing FP8-value-in-BF16 edge|
|Input preparation F32 read+two BF16 writes|0.435|8D per token-layer equivalent; both compact/native buffers are written|
|Combine shared F32 read+final F32 write|0.435|8D per token-layer equivalent|

`ds41_bulk_input` (`:43–49`) really writes BOTH operand buffers; `native_hidden` (`:115–123`) performs the extra native hidden pass; `combine` (`:124+`) reads the shared branch and routed outputs. The once-per-route model changes ONLY GU input to2D/route and hidden read to2H/route, retaining all other terms. It is not the true unique DDR minimum: token inputs shared by six routes can be reused from caches.

## Unknowns and sensitivity

Exact encoded payload is `sum(call,expert) W_format * ceil(Q/BN)` with actual BIG/SMALL allocation, source formats and nonempty tails, NOT simply model bytes×number of layers. Per-expert rosters are missing from this run, so N128 is an explicit full-tile proxy. Hot experts reread weights for successive query tiles; a128-column amortization is NOT expert-once traffic. Setting effective weight columns64 doubles the6.133TB term. If all compact route mass also used BM64 GU, another8.578TB input reads appear: combined hypothetical54.548TB/40.393GB/s whole/116.364GB/s active. This is sensitivity, not an actual measurement or rigorous upper bound; sparsely filled tails can cost more per useful route. Actual route/format histograms would narrow it.

Conversely tiled operands/weights can hit L1/L2/L3 and need not all cross DDR. This payload model omits repeated IQ2 code/scale instruction loads, cacheline overfetch, metadata/routing/grouping/capture, scratch, LDS traffic and native quantization arithmetic. TAIL guards skip inactive16-query WMMA fragments, while a nonempty descriptor can still decode a full weight M tile. Allocated scratch capacity and sentinel grids are not treated as bytes loaded. The estimate therefore provides transparent scale and formulas without relabeling logical bytes as external requests.

Reproduce without GPU:

```sh
python bench/estimate_routed_ffn_bytes.py \
 /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1 \
 --wall-seconds 1350.421419 --routed-seconds 468.767746748 \
 --output /tmp/routed-byte-estimate.json
```

JSON stores exact route deltas, separate read/write components, dimensional constants and assumptions. Precision/power/serving policy remain unchanged.
