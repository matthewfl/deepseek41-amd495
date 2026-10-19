# Manual adaptive-runtime serving

Run from `/home/llm-server/ds41-adaptive-runtime`. This starts a foreground
localhost server and holds the shared GPU benchmark lock. Stop with Ctrl+C.
No service or automatic startup is installed.

For latency diagnosis, add `--owner-stack-seconds 15` to periodically write the
model owner's Python stack to server stderr. It records at most 32 file/line/
function entries per sample, without locals, tensor values or source lines.
This is opt-in sampling, not a GPU profiler or a proof of time spent in a phase.

```bash
scripts/serve.sh --port 8041 --max-context 128 --expert-gib 96 \
  --context-mib 512 --max-active 2 --mtp --expert-prefill-gemm \
  --retain-experts --sample-mib 16 --sample-every 1024 \
  --idle-quantization-dir cache/idle-sidecars
```

The normal launcher defaults still omit these experimental options. The combined
HTTP smoke test uses the same settings with port 18041 and `--sample-every 1`
to exercise capture; that dense sampling adds overhead and is not a TPS setting.
The combined live test passed (`records/http-adaptive-live.json`), but required
177 pressure-admission retries. It validates protocol/state cleanup rather than
good latency or actual idle tuning. Later source changes need their own checks.
Only 128-token context is used in this smoke configuration. Larger contexts need
separate memory, correctness and performance qualification.

The OpenAI-compatible text endpoints are `/v1/completions` and
`/v1/chat/completions`, with JSON or SSE streaming. For example:

```bash
curl http://127.0.0.1:8041/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ds41-adaptive","prompt":"The capital of France is","max_tokens":3,"temperature":0,"stream":true}'
```

Generation currently supports greedy decoding. Unsupported sampling/tool options
are rejected. `/health` reports liveness; `/ready` also checks admission state;
`/metrics` reports scheduler and backend state. This launcher binds localhost by
default; it has no authentication layer.

To experiment with automatic improvement of already compact experts, add
`--publish-local-refinements` together with `--idle-quantization-dir`. This is
disabled by default. A fresh live calibration must pass the configured complete
expert error, improvement and held-out cohort checks; the candidate must match
the checkpoint, codec and currently assigned immutable baseline. The old compact
expert must already be resident. Loading is asynchronous, publication uses the
existing owner boundary, and evidence expiry is checked again at publication.
Pressure pauses staging. This option does not convert native experts to compact
ones, bootstrap a mixed assignment, or certify global model quality. An all-native
server therefore will not refine anything merely because the flag is enabled.

`/metrics` exposes `local_refinements`, `precision_transitions` and
`precision_epoch` when configured. Transition metrics distinguish staging from
publication, failure and cancellation, and show the bounded pending jobs and their
evidence deadlines. Calibration reports remain local observations; their
`publication_authorized: false` field is not global model-quality approval. The
separate, explicitly enabled refinement policy consumes qualifying live reports;
saved report files are not restored as approval on restart.

`--assign-local-initial-tiers` additionally enables experimental native-to-compact
assignment. It requires `--retain-experts`, `--idle-quantization-dir` and sampling.
It is disabled by default. The server scores both the uniform and weighted FP2
records against native complete-expert execution on held-out requests. A separate
initial nomination uses the existing absolute-error/cohort limits: an exact uniform
record need not claim an improvement over itself. Already compact assignments still
use the refinement policy rather than this initial selector.

The selector verifies an actual payload saving and preserves the current native
hot set. It retains at most 64 nominations, without raw vectors or GPU leases,
for fair bounded retries at accepted and idle owner boundaries. Evidence expiry,
pressure, transient headroom and old-version residency still gate staging.
`--tier-min-residence-seconds 60` is the default shared residence interval for
initial assignments and native upgrades. The interval starts at actual publication;
known zero-error compact versions do not trigger a native upgrade with no estimated
benefit. Ready jobs can publish during owner idle maintenance only with no request
contexts or verification snapshots outstanding.

`/metrics` exposes `local_initial_tiers` with bounded nomination identities, byte
savings, deadlines and counters. Reports expose `assigned` and `initial_choice`;
the older `decision` field remains the compact-refinement verdict. Neither is
global model-quality certification. The real expert tested so far fails initial
eligibility and stays native; a successful constructed small-expert test is not
evidence that the released model will meet quality or throughput goals. Restart
starts with native assignments and does not restore nominations as approval.

An experimental exact FP4 expert projection can be selected with
`--native-linear-kernel fp4_integer`. Build its separate library first with
`cmake --build build --target integer-fp4 -j32` (the existing CMake configuration
must enable `DS41_GPU_PROBES`). Do not rebuild this library while a process is
using it. It preserves source FP8 activations/FP4 weights and BF16 outputs;
temporary integer limbs are capped at 16 MiB per call, with reference fallback
for larger calls or unaligned weight storage. FP8 dense execution is unchanged.
This option is incompatible with compiled regions and remains opt-in. The
integrated short model test improved warm decode about 15%. Two interleaved MTP
adapter requests also pass, but concurrent HTTP and combined grouped-prefill
execution with this profile still need qualification.

`--native-linear-kernel fp4_integer_fp8_tiled` additionally combines the existing
FP8 tiling path with integer FP4 experts. Its short target replay matches logits
exactly and measures roughly 1.96 TPS warm decode versus 1.61 TPS reference.
The combined profile, ordered HC, grouped dense/expert prefill, MTP, retention,
focused capture and idle-controller startup now pass the two-stream HTTP screen
in `records/ordered-full-http-live.json`. Sequential/concurrent output matches,
and disconnect cleanup passes. That run had substantial memory-pressure admission
delays; it is correctness evidence, not a throughput recommendation or broad
quality qualification. No idle evaluation or precision publication occurred.
The profile remains experimental and does not change defaults.

`--native-linear-kernel fp4_integer_fp8_vector` retains integer FP4 experts and
uses a vector FP8 projection for aligned inputs with at least 2,048 outputs,
K<=8,192 and at most 16 flattened rows. Other FP8 shapes use the existing tiled
or reference fallback. No weight repacking, expansion, extra projection workspace
or precision change is introduced. Build its separate library first:
`cmake --build build --target fp8-vector -j32`. Do not rebuild a loaded library.
This profile requires uncompiled control math, like the other nonreference profiles.

Short warm A/B/B/A target checks with stable routing and ordered HC match logits
exactly and measure about 2.57–2.60 decode TPS versus 2.24 for the previous combined
profile. The 5/10-token prefills measure about 4.56–5.08 versus 3.53–3.92 TPS.
These are tiny warm native-format checks, not long-context or sustained rates.
Interleaved MTP token equivalence, operator checks and the combined two-stream
HTTP/MTP/grouped-prefill/controller smoke pass. The HTTP run stays at native
precision and still has poor pressure-related latency; it is not mixed-tier quality
or sustained TPS acceptance. Inspect `/metrics` `native_operators.dense` for
actual calls/fallbacks and library identity; dense and expert operator instances
are separate. All defaults remain unchanged.

`--retain-experts` uses accepted per-request prefill/recent-decode routes to
prefer resident experts during eviction. Preferences are soft: pressure can still
reclaim them, while live GPU leases/events remain protected. This does not change
expert precision. The measured 8 GiB stress test reduced expert loads by 5.9%,
with only a modest warm decode speed gain; it is not a major performance fix.

The preferred set now covers one expert per observed layer before filling by
popularity when its capacity permits. This later policy refinement has unit
coverage but no measured throughput benefit; the earlier 5.9% result predates it.

`--sample-mib` budgets the parent input reservoir. MTP verification samples are
staged separately (up to 16 MiB of conservative payload/metadata quota across
transactions), then admitted only for committed work. Pressure clears payload.
`--sample-every` controls capture frequency; larger values reduce overhead and
require more traffic for enough disjoint calibration samples.

`--idle-quantization-dir` requires sampling. During idle periods the server may
create bounded immutable FP2S sidecars, fit candidates using training inputs,
and score complete experts on separate validation requests. It yields to
foreground work and pressure. One already-running maintenance chunk or storage
operation can delay an arriving request. Candidate evaluation is exposed through
`backend.idle_calibration`; staging and retention have separate metrics.

**Idle calibration does not currently publish precision changes.** The tested
FP2S candidate failed the absolute-error gate. The runtime continues using its
existing expert versions. Automatic quality-approved tier selection, good
absolute throughput and broader serving qualification remain unfinished.

`--stable-routing` is an additional opt-in experiment. It keeps the original
router projection and normalization while resolving equal selection scores by
expert ID. This avoids the observed ROCm topk instability; it does not activate
the earlier experimental native RMS/HC control profile. `/metrics.backend.routing`
reports stable ties, projection and normalization separately. Long-prompt paired
runs repeat exactly with this option, and the short Paris/Tokyo factual and
interleaved MTP adapter checks pass. Combined HTTP with this flag still needs
its own live qualification. It cannot currently be combined with compiled math. The launch
command above remains the previously smoke-tested configuration.

Idle results remain available in `backend.idle_calibration.latest_evaluation`
and the 16-entry `recent_evaluations` list after status returns to idle. The
latest full report is also saved at
`<idle-quantization-dir>/idle-latest-evaluation.json`. The latest observation for
each expert also persists under `idle-evaluations/main-LAYER-EXPERT.json` in that
directory. These reports do not authorize precision publication.

`--sample-focus --sample-every 1` is an additional opt-in capture experiment.
It initially chooses the first accepted main-model expert in each layer and
concentrates samples there. Per-request caps leave room for independent requests
in each training/validation stratum; per-stratum limits account for the shared
sample budget. An evaluated cohort releases its samples and cools down for five
minutes. An incomplete cohort can yield to another observed expert after five
minutes. Selection from provisional work does not choose a focus target.
This mode has component coverage but still needs actual-traffic qualification.

When idle calibration and retention are both enabled, startup also attaches the
native-upgrade transition controller. Upgrades within the memory-sized hot set
can use version-matched local error observations to prioritize usage times error.
The extra native payload cost is equal across currently supported main FP2S
experts. Unknown/stale observations use a conservative fallback. This path never
authorizes a compact candidate; automatic lower-tier selection remains unfinished.

`--dense-prefill-gemm --dense-prefill-cache-mib 1024` optionally adds grouped
FP8 dense prefill and requires `--stable-routing`. Combined with
`--expert-prefill-gemm`, the 1 GiB paired screen repeats exactly within modes
and measures roughly 4.49–4.58 TPS on two short prompts. Cross-mode probability
differences remain (about 3% TV on the code prompt); this is experimental, not
broad quality certification. The 1 GiB cache preserves local reuse without the
12 GiB experiment's unused inter-request capacity. Decode remains native.
Combined HTTP with these flags, `--native-linear-kernel fp4_integer`, MTP,
retention and sampling every 16 observations passes two-stream equivalence and
disconnect cleanup (`records/integer-http-fixed-live.json`). Long concurrent
requests took about 71–74 seconds; this is protocol qualification, not good
latency. The later bounded IO-prefetch policy still needs its own model test.

`--ordered-hc` optionally accelerates the source-F32 HC projection while keeping
the original normalization and Sinkhorn operations. Build its separate library
with `cmake --build build --target ordered-hc -j32` before launch, and do not
rebuild a loaded library. It requires `--stable-routing` and uncompiled source
control math. The checked fast path covers 1..128 rows with the released HC
shape; larger, strided, unaligned or reduced-precision inputs use source BLAS.
The short integrated screen preserves exact logits and measures about 2.23–2.25
TPS decode with the combined native kernel profile. Interleaved MTP passes;
long-context and complete HTTP qualification of this option remain pending.

Experimental bulk prefill: add `--bulk-prefill-gemm --stable-routing` instead of
`--expert-prefill-gemm`/`--dense-prefill-gemm`. Existing
`--dense-prefill-cache-mib` and `--expert-prefill-workspace-mib` still bound the
cache/workspace. This changes GEMM accumulation order and has substantial
whole-target distribution drift on the initial screen; it is not quality-qualified
or the default. See `PERFORMANCE_64K_ACCEPTANCE.md` before interpreting throughput.

Experimental compiled sparse attention is available with
`--fused-sparse-attention` and
`CPATH=/home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include` in the
launcher environment. It is restricted to gfx1151 wave32 and uses compiled
TileLang GPU attention with eager host control. This changes floating-point
accumulation order; full-model quality and64Kthroughput remain unqualified.

Add `--batched-engram` for bounded native NVMe row gathers and long initial
prefill index admission. This preserves table precision and tested BF16 lookup
values. Each native gather is capped at65,536rows, with at most32reader workers;
aggregate prompt indices remain bounded by configured context and hash columns.

`--indexer-workspace-mib 2048` enables experimental bounded query scoring during
initial prefill (allowed16..4096MiB). This avoids the full sequence×heads×context
score allocation. Persistent candidates, Q/K and result storage are additional.
`--dense-prefill-chunk-rows 512` or2048 reduces bulk dense chunk count; values
above128require `--bulk-prefill-gemm`. Derived activation/GEMM scratch is capped
separately at512MiB in bulk mode; full returned output and the weight cache are
additional. These options still require real long-context and quality validation.

`--suffix-prefill --indexer-workspace-mib 2048` enables experimental cold-text
prefix pruning after the final global KV source. MTP is currently excluded.
This path has not passed strict whole-model replay admission; it remains opt-in.
It preserves logical route/sample positions and raw ring/cache dependencies.
See `PERFORMANCE_64K_ACCEPTANCE.md` before using its results.
