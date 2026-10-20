# DeepInfer bounded replay versus our native prefill

Source-only follow-up to DEEPINFER_SOURCE_REVIEW.md. Upstream `774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`; native serving `02638277dd56dae114669be3e62de10e01ab8b49`. No GPU/build/server change. Line numbers below refer to those trees. Current manual script is `scripts/start-lucebox-decode.sh`.

## This is partly implemented already

The manual script enables `LUCE_DS41_CAUSAL_DECODER_TAIL=1` (line98), `LUCE_DS41_KV_ONLY_SOURCE_PREFIX=1` (114), `LUCE_DS41_MONOLITHIC_LAYER_MAJOR=1` (118) and `LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL=1` (127). They are different optimizations:

* `deepseek4_graph.cpp:13410–13422,13560–13575` implements an explicitly **dependency-cone**, not fixed-window, suffix. It accepts only a cold complete text prompt, complete layer range, final logits and no tail hook. It finds the deepest KV source, rejects later Engram/source layers, then progressively reduces the required suffix after that source.
* `graph.cpp:13596–13602,11472–11475,12688` can execute the last source layer's early prefix as KV-only when ratio1, device-only boundaries and other exclusions hold. Thus projection/cache work needed by later layers survives even if source-prefix FFN/output work is omitted.
* `graph.cpp:3240–3280` analytic contiguous causality removes an explicit quadratic mask for eligible chronological KV layouts. It derives the same window rather than truncating consumer computation. This flag does **not** implement YoCo replay.
* Layer-major scheduling serializes layers/bands and reuses scratch (`11268–11284`); device residual retention (`13426–13444`) avoids host boundary copies. Neither alone changes the dependency cone.

There is also an older, different `LUCE_DS41_DECODER_BOUNDED_REPLAY` implementation at `deepseek4_backend.cpp:2832–2870,4648–4677`. Its own comment explicitly calls it **not exact**. It runs only with `moe_hybrid_` and a compute runtime, dense prefill and compatible draft capture; a snapshot before prompt end disables it. It keeps only `n_swa`128 final rows, not upstream's window+backtracking140. It therefore does not enable the desired upstream algorithm for our monolithic configuration. Do not turn this flag on expecting an exact additional optimization or MTP rollback coverage.

## Why a fixed140 suffix is different

Actual official1017 config:40 layers, SWA128, last compressed KV source20, index sources24/28/32/36, Engram1/14. Native sources are resolved by loader and `deepseek4_kv_source_layer`, rather than assuming every index source also creates compressed KV.

DeepInfer `hugging_face/config.py:158–161` puts its consumer boundary at the first ratio1 layer (20); its generic predicate in `models/v4_modules/yoco.py:18–21` includes layer20. Most importantly this model's defaults explicitly set `yoco_swa_share_hidden=False` (`hugging_face/config.py:47`). The generic comment that consumer SWA may project from shared hidden **must not** be used to prove exact140-row computation here. Query and residual/HC state continue to depend on prior consumer layers' activations. Fixed suffix replay drops warm-up context and changes boundary activations; it is a model/runtime behavior to qualify against official reference, not just a different tiling of identical mathematics.

DeepInfer carries all HC lazy fields through compaction (`yoco.py:77–91,104–119`): residual, post mix, combination mix and pre mix. It also gathers top-k/candidate rows and clears derived candidate schedule metadata (`120–125`). Full-source KV is written before consumer compaction (`attn.py:672–705,769–780`), independently of the compact query/residual layout. Therefore truncating only the residual while leaving stale full-length selection or HC coefficients is invalid.

Their bound is window+backtracking (`prepare_tensor_input_v4.cpp:348–358`), with explicit visibility floor and zero-padded history at150–155/361–390. Compressor history uses ratio+backtracking−1 (`cache_engine.py:132–134`). Our exact path instead preserves enough preceding consumer activations by a layer-dependent cone. It temporarily adjusts `swa_floor`, carries `pre` and full HC residual at absolute row offsets, and restores the floor after each layer (`graph.cpp:13560–13643`). Shared selections use original absolute rows;64-row rounding preserves WMMA lane coordinates. MTP feature capture and arbitrary prefix/continuation paths are excluded by its admission restrictions, so no blanket suffix-replay claim applies to them.

## Remaining work and realistic ceiling

For exactly65536 prompt rows, native source formula is:

`required(i)=min(N,128+(40-i)*127)` for layers21–39, with first retained row rounded down to64.

This yields `[2560,2432,2304,2176,2048,1920,1792,1664,1536,1408,1280,1152,1024,896,768,640,512,384,256]`, total26752 consumer-layer token rows. A fixed140 suffix across these19 layers would process2660, saving24092 layer-token rows. The unpruned19-layer work is1,245,184 rows: the current exact schedule already removes97.85% of that count. The additional saving is only1.75% of21×65536+26752 layer-token rows, **before** accounting for KV-only prefix savings and unequal layer/kernel costs. This is not a wall-time estimate and cannot justify a large claimed prefill gain.

The preserved actual trace prompt had65553 rows; `records/policy-prefill64k-roctx-server.log` reports layer34=913,35=785,36=657,37=529,38=401,39=273. These are consistent with the same formula/64-row alignment. The final layer is256 rows for exactly64K,273 for64K+17, not128.

Decision: do not implement another replay variant to chase the500TPS gate now. It would alter boundary numerics, require MTP/HC/restore tests and replace an already strong pruning path for a modest remaining row count. Preserve current qualified flags and prioritize functionality/quality. If investigated later, add a separately named explicit approximate mode with window+maximum rejection history, actual full-source/HC/top-k compaction, and compare official task quality plus logits/state error. Do not silently replace the current dependency-cone algorithm.

## Current HTTP fixture quota

Four checkpoint slots with64MiB pinned quota are sufficient for the root's512-context qualification, including three DSpark target feature layers. Actual production snapshot sizing from `adaptive/serving-tests/session-snapshot-sizes.json` gives15,372,288 bytes at512 rows with those features: four=61,489,152 bytes, leaving5,619,712 bytes under67,108,864. Without MTP features four=30,031,872 bytes. This bound covers any actual completed fixture snapshot length <=512, rather than guessing an assistant answer's tokenization in advance.

The checker submits at most32 output tokens per turn and three turns per conversation, but actual rendered prompt lengths must be taken from the server's returned usage. Generated answers are not known before execution; no claim of exact pre-run token count is made. The fixture must mark a prompt/context overflow or absent usage unscored/failed instead of assuming retention. Four slots do not necessarily retain four user sessions: HTTP may preserve both an ancestor and generated checkpoint. Root's two-session/four-slot profile is the intended capacity test. Cancellation runs after the retention checks, so its unrelated request cannot consume a slot before A/B revisit is measured.
