# Current state

2026-10-21. This file distinguishes implemented code from integrated qualification.
The intended behavior is defined in [design.md](design.md).

## Implementation

| Area | Current implementation | Remaining qualification or work |
| --- | --- | --- |
| Standalone server | One repository builds HTTP serving, native execution, GGML kernels and checkpoint conversion. | Current-build full-model acceptance. |
| Official checkpoint initialization | Server-owned catalog, tokenizer/Engram metadata, expert quantization, resumable conversion and checkpoint-bound artifact publication/reuse. | Official conversion completed; native startup, a 1K smoke request and a complete cold 64K request pass. Both single-stream targets pass: 512.28 prefill TPS and 10.753 decode TPS at 64K. |
| Numerical representations | Preparation preserves BF16 and official FP8 codes/scales through existing MXFP8 layout; compact baseline is IQ2_XXS gate/up and Q2_K down. Official FP4 upgrades retain separate original scales. | Full-model validation of newly prepared artifacts; additional compact tiers. Native F32 HC storage and BF16 Engram execution casts are implemented; the Engram GPU reference fixture passes. |
| Memory adaptation | Automatic optional allowance follows Linux available memory, PSI and cgroup signals; unused MTP reservation is acquired on demand. Pinned owners, completion leases and optional-first reclamation are implemented. The normal prompt embedding and HC host payloads now use admitted page-owned pinned storage. | Integrated pressure/recovery and request latency tests. Partial baseline startup and automatic coverage recovery are implemented and tested with the actual catalog worker; real-model low-memory qualification remains. |
| Expert demand loading | Bounded catalog demand queue and GGML dispatch hooks restore routed groups with leases; ordinary fully resident path avoids route readback. | Startup can leave missing baseline groups within a bounded physical allowance. The catalog restores demand groups, protects in-flight leases, replaces unused groups and recovers coverage from freshly sampled headroom. CPU worker lifecycle and GPU demand-load/eviction/recovery fixtures pass; actual DS serving under pressure remains unqualified. Paged and speculative learning both use journal-only transactions; they retain no full-model expert roster. |
| Idle quantization | Actual activation capture, per-expert mismatch evaluation, candidate persistence/revalidation and ready publication. Short-request capture and terminal idle collection are now wired. | The 64 MiB quantizer scratch is now admitted inside mandatory workspace, and foreground waits for its physical retirement. Reserve-only pauses permit that admitted CPU work; real pressure cancels it. The official-artifact run produced six newly persisted local refinements and actual compact publication (0→1). Process-restart reuse remains unqualified. Default asynchronous rollback is implemented independently of the optional global-quality gate; CPU store/history, actual GPU owner/CAS/retry and fake-backend HTTP checks pass. Full-model rollback and cold-process reuse remain unqualified. All six persisted official-artifact candidates now pass candidate-specific native decode/bulk numerical checks against an independently decoded CPU reference on synthetic activations. Reserve-only replacement now reuses a ceiling frozen from actually owned optional payload; its admission/race fixtures pass. |
| HTTP lifecycle | Worker exception boundaries, strict request framing, streaming, disconnect cancellation and shutdown. | Continued full-model concurrent serving qualification. |
| Concurrent serving | Normal local text-only autoregressive configuration selects the existing gathered paged engine for 2..4 streams; bulk staging is selected from workspace capabilities. Missing experts use invocation-local demand loading. MTP, vision, distributed execution and paged KV offload remain unsupported. | Host tests exercise real HTTP scheduling, two-slot admission/decode/retirement and paged-prefix restoration. The actual 1K cold/continued pair passes the behavioral/cache screen below. Cold two-stream 64K serving now passes the HTTP runtime and marker-isolation screen (299.98 seconds). Each stream ended naturally at 13 output tokens, so this does not qualify complete decode throughput. The immediate continuation pair failed graph-bank admission; bank-aware cache eviction is being stress-tested and extended to include host graph metadata. Continued serving and full-model concurrent MTP remain unqualified. |
| KV reuse | Serial continuation retains a live KV alias. Adaptive paged serving retains full compressed pages by reference, privately copies one partial tail page, and snapshots the bounded raw ring, compressor/indexer state and Engram history. Prefix-aware admission reserves only suffix pages; active inference retains its own page leases when cache entries are evicted. No sequence-level expert precision roster. | Model-free page ownership, partial-tail fork, exact state restoration and shared-prefix admission tests pass. Actual 64K serial continued requests are qualified below; concurrent GPU numerical/performance qualification remains required. |
| Engram | NVMe lookup and io_uring batching remain. Adaptive read-ahead uses two reusable admitted, pinned bands with cancellation and error wakeup; the extracted tiny-table lifecycle fixture passes. | Current-build latency/overlap profile at 64K. |
| MTP | Official draft preparation, explicit reserve transitions, bounded touched-row rollback and position-aware speculative sampling are implemented. | The native 7.404 GiB official artifact is prepared; opt-in serial launch and materialized-workspace accounting are wired. Native FP4/BF16 operator probes pass. An isolated actual-artifact load/free succeeds in 5.901 seconds with one 7.404 GiB pinned copy, VmLck 7,763,648 KiB and zero process swap. The first combined startup failed admission. A subsequent quiescent baseline-retirement handoff resampled actual headroom and successfully admitted the draft without weakening the host guard. Actual integrated MTP generated 32 tokens at 1K context, with native acceptance rate 0.85 and 8.966 decode TPS. Streaming usage propagation is fixed and the unchanged strict qualifier now passes the actual 1K/32-token MTP smoke test (0.85 acceptance, 9.064 decode TPS). The complete 64K MTP request passes the strict execution qualifier but is slower: 243.47 prefill TPS and 5.764 decode TPS, with 0.7268 acceptance. Its continuation repeats prefill rather than reusing KV; it was cancelled. Full-model rollback and continued MTP remain unqualified. Concurrent MTP still needs the integration described in concurrent-mtp.md. |

## Reading idle-learning evidence

`backend.maintenance.samples_offered` counts successful enqueues;
`samples_dropped` counts failed offers separately. Thus 40 offered/40 dropped
means 40 accepted and 40 dropped. `sample_records_processed` establishes worker
consumption. `idle_evaluated` counts completed evaluator calls, including cohort
waiting; it does not establish numerical evaluation, acceptance or publication.

The 2026-10-21 official-artifact run had only three requests and stopped
immediately after the continuation. It cannot qualify idle refinement: three
identities cannot supply the frozen older and fresh train/validation cohorts.

Next run, save full timestamped `/metrics` after each request, after three seconds
idle, and after up to 45 seconds recovery. Check accepted/processed deltas,
cohort outcomes, foreground/cancellation/failure counters, and memory sample age,
reserve-only versus actual pressure, workspace accounting, PSI and swap. Use
`tools/qualify_learning.py` for the varied cohort; keep numerical acceptance,
persistence, queueing, publication and restart validation as separate evidence.

Cold bulk prefill can stop at an exact checkpoint boundary, import only newly
completed compressed groups, save bounded rolling state, and resume the same
staging cache. It does not send a large remaining prompt through token-wise
prefill merely to retain a checkpoint. Optional cuts shorter than six tokens
are skipped on this bulk path; short gathered prompts can still capture them.
Restored prefixes currently prefill their uncached suffix through the gathered
engine; accelerating very long restored suffixes remains future work.


The concurrent cold-prefill stager now applies the shared serial dependency-cone
planner, including eligible KV-only source-prefix work. It retains bounded
chunk residual storage, crops retained layer suffixes with matching HC offsets,
and records actual per-layer FFN intervals in the learning journal. This
replaces the earlier full-40N schedule; its historical 65,553-token result
(2,622,120 FFN rows versus the serial path's 1,346,344) describes the old
implementation, not the current schedule or a current throughput result.

A component run with dense-flash attention and the generic Q8 GEMM path used
four synthetic layers over two 512-token chunks: 2,688 FFN rows instead of 4,096, byte-identical retained KV, compressed,
indexer and compressor state/counters, matching Engram token history, and exact
continued-token logits against canonical dense-flash prefill. An interior
checkpoint at token 512 resumes the same cache to token 1,024 with exact bounded
state at both endpoints. Journal tests accept truthful cropped/zero-row
intervals and reject invalid manifests; existing executor lifecycle/import
regressions also pass. The normal-profile numerical check additionally covers
the existing dense-Q8 dispatch boundary: full 512-row tasks use F16 activations,
while cropped 384/256-row tasks quantize activations. Exact late raw-KV equality
is therefore not an appropriate oracle across those different execution formats.
Measured raw-ring NMSE is 2.88e-5 and 6.56e-5; continued-logit NMSE is 7.17e-5.
The small fixture bounds only those late raw rings and logits by NMSE <= 2e-4
and maximum error <= 2% of reference peak. Every other retained field remains
exact. A larger two-chunk geometry keeps cropped tasks on the same activation
precision and passes exact state/logit comparisons, including checkpoint/resume.
Both tests pass under normal defaults; production dispatch is unchanged. CPU
negative tests reject excessive RMS/peak errors, nonfinite data and shape errors.
These tests use random weights and no Engram table;
they do not compare discarded prefix HC or establish full-model performance.
See [paged-prefill-cone.md](paged-prefill-cone.md) for implementation and test
scope. Actual 64K concurrent throughput and continued-request qualification on
the integrated pruned runtime remain pending.

Latest integrated checks: the rebuilt CPU suite passes 42/42 in 14.98 seconds.
The focused native batch passes 10/10 in 7.91 seconds, including HTTP lifecycle,
both cone geometries, the journal, compact publication/idle metrics, baseline
coverage, MTP rollback and shutdown. The new weights-shutdown test runs three
real Engram allocation/free cycles and verifies pinned ticket retirement before
workspace detach. These remain component checks rather than full-model acceptance.

The first startup from the new official artifact rejected compression metadata
before allocating weights: the source config lists 40 main layers plus three
predictor layers, while the prepared main GGUF incorrectly retained all 43 array
entries. Main metadata generation now separates that tail. Locked preparation
can repair this known completed-artifact defect using a crash-recoverable bounded
header journal; it preserves tensor descriptors and the 5,849,088-byte data offset.
The actual migration took 2.44 seconds, retained the model inode/size, preserved
first/last payload sample hashes, and refreshed its completion receipt/manifest.
Tests cover interrupted repair and rejection of changed artifacts. The normal
checkpoint launcher then reached HTTP readiness and completed both smoke and
64K inference. The throughput results below distinguish this artifact from the
legacy import.

The actual 79-tensor native MTP artifact has also been loaded and freed without
loading the target model: three layers, width 5,120, 128 routed experts and block
size five. Single-copy pinning and zero swap were observed. The small probe and
log are under `~/.cache/ds41-runs/official-integrated/mtp-loader-probe.*`.
This qualifies loader compatibility, not speculative execution or throughput.

## Current measurements

The official-preserving prepared artifact now meets **both single-stream targets**:
**512.28 prefill TPS and 10.753 decode TPS** on a complete cold 64K request.
The request prefills all 65,536 tokens and commits all 256 requested outputs.
This is one active stream with strict autoregressive decoding,
73,728 maximum context and 8,192-token chunks. Preparation was not running.

| Official artifact revision | Uncached input | Prefill time | Prefill TPS | Committed outputs | Decode time | Decode TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial native path, `4225988` | 65,536 | 298.8567 s | 219.29 | 256 | 22.6637 s | 11.296 |
| Wide BF16 result + bounded packing, `6406ef2` | 65,536 | 143.8545 s | 455.57 | 256 | 22.5663 s | 11.344 |
| Native MXFP8 Engram result, `a626c1a` | 65,536 | 127.9303 s | 512.28 | 256 | 23.8072 s | 10.753 |

The new run completed every requested output token and generated coherent text;
this observation is not a full-model quality evaluation. Its 1K/32-output smoke
also passed, at 190.64 prefill TPS and 12.36 decode TPS. Continuing the actual
64K conversation reused **65,791 cached tokens**, prefilled only nine new tokens,
and committed all 128 requested outputs at **10.896 decode TPS**, with 1.469-second
client-observed TTFT. Continued-request reuse is not a cold-prefill measurement.

At 114.66 seconds after the continuation finished, a saved idle snapshot showed
24 completed evaluator calls and `waiting_older_validation`. The worker consumed
84 accepted samples, with no idle errors or poisoning. The memory decision was
reserve-only moderate, with maintenance permitted, zero PSI and zero process
swap. This demonstrates completed idle evaluation and current reserve-only
maintenance eligibility; the snapshot does not timestamp each call against a
pressure transition. It does not establish candidate acceptance or publication:
only two validation request transitions and
no training transitions had been observed. Shutdown then exited normally without
the earlier workspace-detach error. See `idle-later-metrics.json` and its timed
observation alongside the benchmark evidence.

Current performance evidence is under `~/.cache/ds41-runs/official-integrated/engram-bf16/`:
`cold-64k.json`, `continued-64k.json`, `smoke-1k.json`, per-request memory snapshots,
`build-evidence.json`, `process.json` and `server-gdb.log`. The binary uses the
native implementation through `a626c1a`; the benchmark client revision is recorded
separately in build evidence. Intermediate evidence remains in `bounded-pack/`,
and initial-path evidence in `strict/`. The timed idle observation described above
belongs to `bounded-pack/`, not the latest throughput run.

The phase timers show where the remaining time goes. These are executor phase
totals, not disjoint per-kernel profiles; the legacy artifact also differs in
numerical encodings, so that column is a comparison rather than a matched control.

| Phase | Official initial | Bounded packing | Engram current | Legacy import |
| --- | ---: | ---: | ---: | ---: |
| Attention compute | 170.901 s | 58.232 s | 57.724 s | 54.496 s |
| FFN compute | 84.191 s | 48.578 s | 48.842 s | 52.942 s |
| HC pre, including graph setup | 12.186 s | 9.370 s | 9.265 s | 4.966 s |
| Engram apply | 19.827 s | 20.180 s | 3.874 s | 4.272 s |
| Attention graph construction | 6.493 s | 2.706 s | 3.295 s | 3.516 s |

`a626c1a` removes the legacy F16 accumulation safeguard only for native MXFP8
Engram projections. All three projection builders share one precision helper;
other codecs retain explicit F32. MXFP8 keeps its stored codes/scales and F32
accumulation, with BF16 result rounding for wide batches. The independent
rounded-projection/full-update oracle passes; the separate old-F32 screen gives
full Engram-update NMSE at most 1.14e-8 in the fixture. The actual-model result
above verifies throughput and coherent generation, not broad model quality.

The performance milestone is achieved for this single-stream workload. Remaining
acceptance still includes concurrent serving, integrated MTP, memory-pressure
recovery, and actual learned compact publication/restart reuse. The overall
server-design goal remains active.

### Dispatch and allocation fixes

`51fdaf5` stages default-precision wide MXFP8 products through BF16 output with
F32 accumulation, then restores F32 graph storage. Narrow decode, explicit F32
precision and padded destinations retain their previous behavior. Real-weight
component speedups are 6.8–8.4×; [the dispatch audit](native-dense-dispatch-audit.md)
records the precision boundary and sampled error. No resident decoded-weight
shadow or replacement integer quantization was introduced.

The first attempt (`bf16-output/`) passed smoke but aborted during cold 64K on
native GPU scratch allocation. The captured stack identifies full noncontiguous
activation packing: grouped Output A requested a 1 GiB F32 pack. Its incomplete
benchmark is not a valid TPS result. `6406ef2` reuses one matrix pack across the
existing serial group loop, reducing that shape to 128 MiB without extra GEMMs
or changed arithmetic. The constrained operator test covers actual permutation,
gaps, broadcast and physical refund; the old pack exceeds its physical cap.

`78b703b` separately allows explicitly admitted mandatory pool scratch to use
same-address pinned host storage after native heap OOM. Placement stays with
physical ownership through cache reuse and release. There is no destructive
inline pool trim or unadmitted/pageable fallback. The combined build passes eight
focused GPU checks: packing/output, pinned-pool failure and capture/replay,
Engram, shutdown, graph host mapping, MTP rollback and both prefill cone geometries.
The subsequent actual-model run above completes both cold 64K and continuation.

## Current learned-expert qualification

The official-artifact server (`a626c1a`) served 32 varied eight-output-token
requests and one owner-publication probe. Within 275.15 seconds it captured
activations, completed local evaluation, persisted six new candidates, revalidated
persisted proposals within the same process, queued candidates and increased
`compact_published` from zero to one. At the publication snapshot the memory
policy was still reserve-only moderate with admitted maintenance permitted.
Earlier capacity deferrals were temporary; owned-footprint replacement progressed.

| Layer / expert | Current incumbent → candidate NMSE | Older incumbent → candidate NMSE |
| --- | ---: | ---: |
| 1 / 317 | 0.156853 → 0.100012 | 0.156154 → 0.098112 |
| 3 / 153 | 0.138378 → 0.075235 | 0.139155 → 0.076615 |
| 6 / 122 | 0.185339 → 0.118777 | 0.183225 → 0.117342 |
| 7 / 207 | 0.245687 → 0.131974 | 0.245284 → 0.128253 |
| 7 / 245 | 0.139696 → 0.075498 | 0.140475 → 0.074823 |
| 9 / 197 | 0.225832 → 0.119258 | 0.227880 → 0.116324 |

These are CPU local weighted-FFN comparisons on real served activations against
higher-fidelity checkpoint experts, with separate current/older held-outs. They
are not a whole-model quality score or candidate-specific native GPU oracle.
Same-process artifact revalidation is not process-restart recovery. The server
subsequently exited normally; MTP startup in a new process is now being qualified.

Evidence: `~/.cache/ds41-runs/official-integrated/learning/cohort-0.json`,
`final-metrics.json`, six validated sidecars in repository `state/experts/`, and
`engram-bf16/server-gdb.log`. The timed publication observation and sidecar IDs
are preserved in the qualifier artifact.

## Legacy import comparison

Two completed HTTP requests used 65,536 **uncached** input tokens, one stream,
strict autoregressive decode, and the explicit existing
`DeepSeek-V4.1-Flash-1017-IQ2-Q2-bootstrap.gguf` import. Resident experts use
IQ2_XXS gate/up and Q2_K down; adaptive native FP4 promotions stayed enabled.
These two older measurements do not use the new official BF16/FP8 preparation pipeline.

| Request | Prefill time | Prefill TPS | Committed outputs | Decode time | Decode TPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| First cold request | 125.3723 s | 522.73 | 256 | 22.4329 s | 11.412 |
| Second cold request, same process | 125.2619 s | 523.19 | 256 | 23.1920 s | 11.038 |

Both complete cold requests meet the requested 500 prefill TPS and 10 decode TPS
thresholds together. Each includes 65,536 actual uncached tokens and all 256
requested output tokens. This establishes the single-stream performance milestone
for the imported artifact, not completion of the full server design.

The prior repeated-request regression was traced to a native-heap preflight that
selected a pageable-host residual path before releasing previous decode arenas.
Adaptive residual allocation now reaches the admitted native-or-pinned allocator
on every request, preserving device HC and layer-scoped Engram release. The two
runs above qualify the fix in one live process.

The first successful request needed a 2,280 MiB graph buffer while the 160 GiB
native heap had insufficient safe headroom. Admitted graph buffers can now use
locked, same-address host mappings. A missing placement-permission forwarding
method in the tracked reservation wrapper was found by full-model testing and
fixed with a binding regression. The 64 MiB copy fixture measured 243.0 GB/s
native-to-native, 239.4 GB/s native-to-mapped and 238.0 GB/s mapped-to-native,
counting read plus write bytes; these are copy rates, not inference throughput.

Actual serving also published native FP4 expert upgrades and accepted activation
samples. That establishes live promotion/capture, not learned compact replacement
quality or publication. A separate HTTP conversation test restored 1,039 cached
tokens, prefilled only nine new tokens, and logged `copied_kv_bytes=0`.
A subsequent actual 64K conversation continuation restored 65,791 cached tokens,
prefilled only nine new tokens, and generated all 128 requested tokens at 10.878
TPS. Its time to first token was 1.084 seconds, with `copied_kv_bytes=0` in the
server log. Paged multi-stream reuse still needs full-model qualification.

The corrected two-stream 1K cold smoke and actual continuation both pass. The
cold pair completes in 17.21 seconds. Both continued requests restore 1,037 cached
tokens and prefill only 32 new tokens; both return their own sealed key, and the
scheduler reports two active decoders. The continued pair completes in 5.55
seconds. These are transport, cache and behavioral isolation checks, not a
fixed-output throughput or broad model-quality benchmark.

The original continued pair missed both prefixes because its sole capture ticket
was spent on an unsupported one-token head. The scheduler now consults the
engine's minimum capture boundary before reserving that ticket and selects the
terminal prompt boundary. Corrected evidence is under
`~/.cache/ds41-runs/concurrent-current/smoke-fixed/` and
`smoke-fixed-continued/`, using runtime revision `7d34fe7`. The actual 64K
concurrent cold pair failed after 269.25 seconds: a Q8 GEMM reached the narrow
MMVQ kernel above its supported batch limit. Both streams ended without final
usage; no 64K concurrent throughput or behavioral result is qualified. The raw
failed report is in `cold-64k/`. Its missing-ID and marker errors follow from the
transport failure, not measured duplicate identities or output-quality failures.
The client now records these distinctions explicitly.

The dispatch failure is reproduced by a model-free Q8 graph at nine columns.
Dense dispatch now clamps the tuning threshold to the actual type/architecture
kernel capacity, retaining the kernel assertion. The fixed GPU fixture passes
12 cases covering widths 1, 7, 8, 9, 13, 14, 16, 17 and an oversized tuning
override. NMSE against decoded-weight/F32-input reference is 1.25–1.46e-5;
this includes the execution path's activation quantization. This component
qualification does not replace a successful full-model 64K concurrent run.


A separate 24-request learning qualification captured real activations, but did
not advance numerical evaluation during more than a minute of fully idle time.
The watch was ended early as maintenance-deferred and inconclusive. It does not
establish a rejected candidate or successful refinement. Pressure/workspace
accounting was subsequently corrected and exercised by the newer run below. The
historical artifact is `idle-learning.json` in the same results directory.

A newer real-server run captured 66 requests: 32 with 64 output tokens, 32
shorter requests with new prompts, one recorded capacity-retry request, and one
publication probe. The initial 32-request batch completed in 465.35 seconds but
provided only three validation requests, so its idle watch was ended as
inconclusive rather than waiting for impossible additional samples. The short
batch supplied the missing held-out traffic. Four experts subsequently passed
separate current/older expert-output NMSE gates and persisted integrity-checked
candidate artifacts. The first accepted measurements for each are:

| Layer / expert | Current incumbent → candidate NMSE | Older incumbent → candidate NMSE |
| --- | ---: | ---: |
| 25 / 272 | 0.202465 → 0.092787 | 0.209056 → 0.099826 |
| 29 / 22 | 0.192214 → 0.093457 | 0.198013 → 0.093158 |
| 34 / 319 | 0.361990 → 0.209092 | 0.369401 → 0.208987 |
| 33 / 283 | 0.313475 → 0.185788 | 0.328398 → 0.198219 |

These are local CPU expert-output comparisons against official higher-fidelity
weights on real captured activations. They do not establish whole-model quality,
a native GPU numerical oracle, or publication. One candidate was logged as queued;
its publication remains unproven because owner metrics stayed at an older snapshot.
The run used the legacy prepared model and native source now committed as
`04d77bb`, before the new reserve-only replacement fixes. Candidate-capacity
deferrals occurred repeatedly. The new physical-credit policy, serialized native
admission and file-backed maintenance leases had not yet been live-qualified
at that point; the official-artifact run above now demonstrates publication.

Evidence is under `~/.cache/ds41-runs/idle-learning-current/`: the server log,
`build-evidence.json`, both learning JSON files, `capacity-retry-traffic.json`, and
`final-metrics.json`. The short-run artifact preserves its original schema in a
separate raw copy: the old qualifier's “restart revalidation” flag actually meant
persisted-artifact retry in the same process. The corrected qualifier reports
artifact revalidation; a process restart requires separate process-identity evidence.
The server exited normally after SIGTERM, but workspace detach reported a live
physical ticket. The retained model-owned Engram constants were identified and
are now released before detach; the three-cycle component test passes. Owner
metrics now refresh on descriptor commits and idle boundaries. The later
official-artifact run above qualifies publication metrics and normal shutdown.

Raw outputs, server logs and binary hashes are local data under
`~/.cache/ds41-runs/current-baseline/`, outside tracked source. The cold artifacts
are `http-64k-repeat-fixed-first.json` and `http-64k-repeat-fixed-second.json`;
continuation evidence is `http-64k-real-continuation.json`. The runtime revision
is `02d5ad8`, recorded alongside `binary-sha256-repeat-fixed.txt` and
`server-gdb-repeat-fixed.log`. Preparation was paused during these measurements.

Earlier preserved measurements of 513.51–520.29 prefill TPS and 11.77–11.93 strict
decode TPS are historical comparison evidence, not current-build acceptance.

## Verification and immediate priorities

- Latest completed integrated CPU run: 42/42 targets pass, including real
  checkpoint-converter byte/resume checks, pinned payload ownership/retirement
  and both HTTP acceptance clients. The native CLI parser fixture also passes
  in the server build. The canonical-file reader also verifies that maintenance
  does not require a mapped GPU baseline group.
- Native model-free HTTP/disk lifecycle and CLI checks pass against the
  repository-built server sources. Tests cover streaming, continuation without
  snapshot copies, malformed framing, 400/500/503 handling, cancellation, shutdown,
  disk restart and corruption. These do not establish actual DS behavior.
- The sampling handoff fixture passes through the real journal consumer, pinned
  worker, expert quantizer and artifact store with improved held-out mismatch.
- Demand catalog, demand-restored graph execution and updated sample capture GPU
  fixtures pass. Initial HC replication also passes with bitwise four-copy
  equality, including an odd staging tail. These remain component checks.
- An official-checkpoint dtype audit found F32 HC matrices and BF16 Engram affine
  parameters that the legacy-import path did not support directly. Native HC
  support and explicit F32 Engram execution casts are implemented and component-tested; the new
  prepared artifact now completes inference; broader numerical quality qualification remains.
- Both performance thresholds pass for the legacy import in two complete cold
  64K requests. The official-preserving artifact now also passes both targets at
  512.28 prefill TPS and 10.753 decode TPS. Remaining acceptance
  includes actual concurrent serving, MTP, memory-pressure recovery and learned
  compact expert publication/revalidation. The overall goal remains active.

Full checkpoint conversion can take substantially longer than a benchmark. It is
paused during GPU throughput measurements to prevent CPU and NVMe contention from
contaminating results. Each benchmark has a maximum ten-minute deadline.

## Integrated MTP handoff and streaming qualification

The `official-integrated/mtp-handoff/` run reached HTTP readiness with the
main and draft artifacts loaded together. The handoff measured an initial
1,326,686,208-byte deficit, retired baseline storage and resampled available
memory from 32,036,048,896 to 33,389,367,296 bytes before admitting the draft.
The draft and rollback/journal payload totalled 8,019,181,568 bytes; the
8 GiB host guard was retained. This establishes actual startup, rather than
merely an isolated loader or reservation test.

The 1,024-token prompt completed all 32 requested output tokens. Native logs
report speculative execution, acceptance 0.85, prefill 8.8539 seconds and decode
3.5692 seconds. The HTTP result did not expose `usage.spec_decode_ran` or
`usage.accept_rate`, so `--require-speculation` rejected it and stopped the
pipeline before the 64K run. Its `performance_sample_complete=false` is
intentional: native execution evidence does not repair an incomplete serving
contract. The short-context 8.966 TPS does not establish an MTP speedup.

The next-process MTP learning cohort completed all 32 varied requests and its
300-second observation window without worker errors. It observed activation
sampling, but no numerical evaluation, candidate queueing or persisted-artifact
revalidation: the selected experts lacked sufficient older validation cohorts.
The producer process was PID 907142/start ticks 12339315; this observer was
PID 922634/start ticks 12546026 on the same boot. The saved
`mtp-handoff/restart-learning.json` therefore establishes a real process restart
and an inconclusive reuse attempt, not successful reuse. The server then exited
normally on SIGTERM before rebuilding the streaming metadata fix.

Streaming metadata propagation is fixed in `9cdd543`: actual native speculation
status and acceptance reach terminal usage in all three streaming APIs. Real
emitter and HTTP fake-backend tests cover successful speculation, zero acceptance
and a subsequent autoregressive request without stale metadata. The integrated
HTTP lifecycle test passes after rebuilding. The next actual MTP smoke run,
`official-integrated/mtp-stream-metadata/smoke-1k.json`, passes the unchanged strict
qualifier: 1,024 uncached prompt tokens, all 32 committed outputs,
`spec_decode_ran=true`, acceptance 0.850000024, and 9.0636 decode TPS. The cold
64K test started afterward; no long-context MTP result is claimed here.

Concurrent autoregressive serving and serial MTP are separate supported paths.
Combined concurrent MTP is not implemented: its bounded session state, paged
verification/rollback and scheduler integration are planned in
[concurrent-mtp.md](concurrent-mtp.md). Removing current launch guards would not
implement that feature.

## Complete 64K MTP comparison

`official-integrated/mtp-stream-metadata/cold-64k.json` completed all 65,536
uncached prompt tokens and 256 committed outputs, with truthful streaming
speculation metadata and no request error. Prefill took 269.174 seconds
(**243.471 TPS**), decode 44.413 seconds (**5.764 TPS**), and draft acceptance
was 0.726775944. These are measured regressions against the official strict-AR
512.279/10.753 TPS result, not evidence of an MTP speedup. Both use the same
main/draft preparation lineage; MTP adds its resident draft and execution costs.
During prefill, memory telemetry showed partial baseline coverage (290 missing
groups, 8,141,783,040 bytes reclaimed and 3,841,966,080 bytes reloaded at one
snapshot), zero process swap and zero PSI averages. This identifies a possible
cost to investigate; it does not isolate the regression's cause.

The 65,800-token continuation began another layer-major bulk prefill rather than
retaining the long KV prefix. Its client was cancelled to avoid a redundant
benchmark; `continued-cancelled.json` records that decision. No continuation TPS
or successful MTP cache reuse is claimed. The server returned idle after client
cancellation and exited normally on SIGTERM. Serial MTP cache reuse needs repair
before another full-context continuation qualification.

## Persisted candidate native arithmetic

All six official-artifact refinements from the learning cohort pass their actual
authenticated payloads through registry publication and native FFN execution,
compared with independently decoded CPU reference computation. The fixture uses
real 5,120×2,304 geometry, weighted routes and a duplicate zero-weight route,
with one-token decode and six-token bulk workloads. Maximum NMSE across the
six candidates is 1.021e-6 for decode and 2.452e-7 for bulk; the largest absolute
error is 0.000203358 against that case's reference peak 0.149969. All six
processes exited successfully, taking approximately 1.0–1.4 seconds each.
Logs and immutable IDs are in `official-integrated/candidate-native/`.

The first fixture attempt used three bulk tokens, below the production bulk
operator's six-token minimum. Only the fixture workload changed to six; no
production dispatch guard was relaxed. This validates payload layout/arithmetic
on synthetic activations, not whole-model quality or new quality approval.
The separate real-activation held-out measurements establish local refinement
improvement; cold-process reuse and rollback remain distinct acceptance work.

## Official-artifact two-stream 64K attempt

The `official-integrated/concurrent-official/` cold pair admitted two streams
with actual prompts of 65,550 and 65,551 tokens. The first completed 12 tokens
with EOS (138.3-second prefill, 3.6-second decode). The second failed attention
arena allocation at layer 20, so the pair and its continuation are unqualified.
The server returned a request error, remained ready and unpoisoned, and had zero
process swap and zero PSI averages. The 12-token EOS result is behavioral
evidence, not a complete fixed-length throughput sample.

The allocation failure is an internal mandatory-bank capacity denial: a
4,515,524,608-byte reservation plus 12,737,634,304 bytes already used exceeds
the 17,179,869,184-byte bank by 73,289,728 bytes. Retrying with 128 MiB chunks
still exceeded the bank by about the same amount. Locked host GraphBuffer
fallback had already succeeded; this is not evidence of native VRAM exhaustion
or Linux swapping. Allocation lifetimes and concurrency workspace sizing need
review before another full-context pair.

Before the failure, automatic higher-precision residency grew beyond its 1 GiB
startup allowance: one saved snapshot had 2,162,073,600 hot bytes and 111
versions, with all 7,680 baseline groups resident; later snapshots reached
4,906,967,040 hot bytes. These upgrades sit outside the mandatory bank, so
evicting optional weights alone would not repair its internal capacity check.
The ordinary automatic-growth behavior is established, but real pressure-driven
retirement and recovery remain unqualified.

The concurrent-process restart-learning attempt completed all 32 requests and
its 300-second cap, reporting `inconclusive` with no numerical evaluation,
publication or stored-candidate revalidation. It processed 1,908 new records
and replaced 171 sample-focus banks. Logs show partially collected validation
samples disappearing after bank replacement. The underfilled-bank grace was
16 global sample records, less than one ordinary request's capture volume;
request-aware bounded retention is being corrected before another cohort.
This is a sampling-policy weakness, not a failed quality comparison. The server
then shut down normally before native rebuilding.

The prefill failure retry now fences and retires graph owners, trims completed
context pool storage, and retries once with the existing chunk policy. It does
not increase the workspace bank or trim inside a kernel-pool allocation. A
model-free native regression recreates admission denial from cached physical
charge, verifies actual reclamation, and succeeds with the same allocation.
The integrated regression passes in 0.24 seconds; resolving the full-model
concurrent failure still needs a rerun.

The serial MTP end-state handoff now consumes the already-emitted pending token
with one final q1 forward, emits no extra token, and hands valid logits, feature
tail and position back for ordinary guarded cache publication. A random-model
GPU fixture compares exact logits, captured features, retained state and a
continued q1 against canonical execution, including rejected learning-journal
restoration; it passes in 1.08 seconds. Actual HTTP continuation reuse remains
unqualified. The CPU suite passes 44/44 in 14.53 seconds.

The sample-retention correction is implemented in `653624a`. Popularity and
protection now depend on distinct recently observed request identities rather
than global record volume. A bounded 64-identity ring handles interleaved
streams; recent support uses eight identities. Rare underfilled/mature banks
can rotate after two/four unseen identities, and continuously active banks have
a finite 32-request collection tenure before equally supported challengers may
rotate in. Sample capacities and quality thresholds are unchanged.

The integrated policy and real-worker regressions pass (2/2, 4.32 seconds).
The worker test retains a stable expert's 18 rows, 13 training and four distinct
validation requests across 17 requests with 65 records each, while preserving
bounded rare-expert turnover. This closes the demonstrated record-volume
retention defect; actual new-process saved-candidate revalidation still needs
qualification after the change.

## Two-stream retry after cached-pool reclamation

The `official-integrated/concurrent-retry/` full-model rerun still fails the
second long stream. The new retry path worked as implemented: it physically
trimmed 1,135,215,616 bytes of cached scratch and lowered mandatory bank usage
from 13,238,829,056 to 12,070,043,648 bytes. The attention GraphBuffer retry
then proceeded. A later 132,345,856-byte kernel-pool request was denied with
17,066,057,728 bytes already used in the 17,179,869,184-byte bank. Thus completed
cached allocations were part of the first failure, but reclaiming them alone
does not establish sufficient capacity for the remaining live compute peak.

The first stream completed 13 output tokens after a 138.8-second prefill; the
second returned an error. Neither the pair nor continuation is qualified. The
server remained ready and idle after the error, with zero swap and PSI. Another
long retry is deferred until actual concurrent workspace lifetimes and startup
reservation sizing are accounted for. Its loaded process is being used for the
bounded learning qualification after the request-aware retention correction.

## Learning after request-aware sample retention

`concurrent-retry/restart-learning.json` completes its strict observation gate in
187.70 seconds: 32 varied requests plus one publication probe. The runtime
generated a new refinement for layer 1/expert 85, persisted it, reloaded and
revalidated its bytes, queued it, and increased compact publication from zero
to one. Current held-out NMSE improved from 0.103209396 to 0.0707809323; older
held-out NMSE improved from 0.117676687 to 0.0912096689. Quality comparisons
remain expert-local against the higher-fidelity source on actual activations.

Candidate `96e4a3beccaa4e64b07faf970809dca0c27501dd2282722db5fba3af5321fa2b`
was created during this same process. Its revalidation therefore does **not**
prove cold-process reuse, despite the implementation's `restart=` log spelling.
That qualification remains separate. The server was confirmed healthy and idle
with one compact publication before normal SIGTERM shutdown.

Its actual saved payload also passes native decode and six-token bulk comparison
with the CPU reference: NMSE 2.41404e-8 and 8.55446e-8 respectively. Evidence is
in `official-integrated/candidate-native/96e4a3be...log`.

The geometry-derived admission correction is implemented in `0e98640`. For
two 73,728-token slots it reserves 17,697,382,400 bytes: the unchanged 16 GiB
serial execution allowance plus 482,394,112 bytes of paged payload, 32,415,744
bytes of bounded checkpoint state and 2,703,360 bytes of transport. One admitted
capacity now feeds initial coverage/optional decisions, the actual bank, pressure
accounting and MTP reserve calculations. Its CPU geometry/overflow/observed-peak
regression passes; full-model confirmation is pending.

The owning serial DSpark session (`c13f20f`) has a real bounded step method.
Its complete synthetic target/drafter fixture compares the old compatibility
wrapper with direct session steps in all-accept and forced-rejection cases: all
eight tokens, acceptance, final logits/features and retained cache match exactly.
The integrated session and final-q1 GPU fixtures pass 2/2 in 2.62 seconds; the
actual-owner CPU fixture passes in 0.03 seconds after correcting its HIP SDK
build dependencies. Safe multi-session yielding and paged MTP remain incomplete.

The next machine-local run configuration is
`official-integrated/concurrent-admitted/server.toml`. A root-created temporary
delegated cgroup has been requested so the same loaded process can qualify
concurrent requests, preexisting-candidate revalidation and controlled pressure
without changing Codex's shared cgroup. No pressure or new full-model launch is
claimed until that unit actually starts.

A source audit confirms that subsequent candidates are compared with the actual
currently preferred learned compact bytes, not always the bootstrap file.
Expected-version checks discard stale evaluations before publication. A native
FP4 overlay does not change the compact incumbent: improving the resident
fallback is distinct from approximating an already exact native overlay.

That audit identified the missing default rollback path: publication retired
previous payloads and restoration depended on the optional global-quality gate.
The bounded restore implementation described below addresses that gap without
requiring a full-model teacher.

Default expert rollback keeps one previous artifact ID (or canonical baseline)
per expert in the running process, without retaining its payload. Restoration
loads asynchronously under existing admission, preserves the current version
until an owner-boundary version check succeeds, and preserves native overlays.
Explicit rollback selection/quarantine is journaled with intent, commit and abort
states; interrupted intents recover conservatively. On restart, a selected
historical artifact is authenticated against the official source and proposed
for fresh local held-out revalidation, not granted stale quality approval.
Ordinary multi-generation publication lineage is not retained across cold
restarts: the previous in-process version can then be the canonical baseline.
CPU store/history, GPU owner/CAS and fake-backend HTTP checks pass as detailed
below. Full-model HTTP rollback and cold-process recovery remain unqualified.


## Rollback and interleaved MTP component qualification

The rollback core (`4be9439`) and loopback HTTP interface (`67b7fea`) are
integrated. The CPU build passes all 46 registered tests. The real HTTP
fake-backend fixture passes local/nonloopback peer checks, strict input and
version validation, bounded-queue errors and idle owner completion without a
generation request. See [expert-rollback-api.md](expert-rollback-api.md).

The synthetic GPU rollback fixture passes under GDB with a matching 33-object
overlay linked against unchanged HIP libraries. Its four cases establish:

- A learned B version can restore the previous A through asynchronous loading
  and real device-table publication.
- An active native FP4 overlay remains active while its compact fallback is
  restored; a failed durable commit is retried before success is reported.
- A newer C publication defeats an already-loading A restore through the owner
  version check, and the stale operation's intent is durably aborted.
- A writer failure after possible intent publication leaves B in place and
  completes abort cleanup before reporting failure.

The fixture also verifies rejection of control work after shutdown. Initial
fixture failures were physical-granule alignment and an omitted wait for stream
event retirement; corrections changed test setup, not production guards.
Evidence: `/tmp/ds41-rollback-gpu-publication-gdb.log` (inferior 959420 exited
normally), `/tmp/ds41-rollback-overlay/manifest.json` and `link-command.json`.
No full model was loaded, and this is not a full-model HTTP/restart claim.

The DSpark session fix (`e87b712`, fence follow-up `708669c`) gives each session
its own incremental projected KV windows while sharing serialized projection
graphs. All four acceptance/rejection and incremental-off/on numerical cases
match isolated execution exactly: draft hidden/confidence outputs, target
KV/compressor state, logits/features/tokens and retained learning records. Each
yield returns the shared rollback arena; completed sessions release their
projected windows and teardown returns the bank to zero usage. Evidence:
`/tmp/dspark-interleaved-owned.log`. This establishes serial-session interleaving,
not paged MTP scheduling or a new full-model throughput measurement.

The paged MTP fixture exposed a dense-versus-paged numerical difference.
An initial attribution to missing DS4.1 top-k selection was incorrect: the
shared-index branch does build selection for gathered Explicit attention too.
The misleading comment concerns a ratio-4 compressor subgraph, not the DS4.1
shared-selection branch. No DS4.1 attention-row omission is established by this
audit; actual indexed-path numerical qualification remains necessary.
One confirmed arithmetic distinction is that gathered attention uses the
current transient F32 KV row, while dense masked-ring attention reads its F16
stored version. Exact three-row versus sequential paged execution isolates
batching correctness; it cannot prove cross-path numerical equivalence or
whole-model output quality.


## Fresh native integration checks (2026-10-21)

A complete 32-thread native build at `997c0c7` replaced the temporary object
overlays used for earlier checks. All six independent component cases passed
under GDB against matching headers, executables and libraries: DSpark session,
paged target transaction, synthetic 64K paged target transaction, expert rollback,
paged indexer and HTTP lifecycle. GPU work was serialized with the common
exclusive lock. These are component correctness checks, not new model throughput
or concurrent HTTP qualification.

The first large cold-prefill cone case failed its exact feature comparison. Its
independent dense reference requested logits while reading a residual buffer
that does not contain the final HC boundary in that mode. Commit `3872925`
removes the unused logits request from that reference; the unchanged exact
feature assertion then passes under GDB. The combined tail-and-logits API is
being corrected separately rather than treating the reference correction as
proof that every API combination is valid.

Evidence is retained in
`~/.cache/ds41-runs/integrated-native-997c0c7/components/results.json` and the
adjacent build and per-case GDB logs, including the initial failed comparison.
The two-slot public DSpark session numerical fixture has separately matched its
isolated references, but its provider teardown assertion still fails; it is not
a passing lifecycle result. Paged MTP scheduler integration and complete scratch
admission remain unfinished. The earlier single-stream 64K throughput result
remains the qualified performance result; these checks do not replace it.


Follow-up `2db6552` corrects the combined logits-and-HC-tail API: final-band
rows come from its actual final output, while preceding rows retain the normal
residual source. The large GPU regression requests both outputs and compares
the complete 128-row HC tail exactly with an independent HC-only execution.
It passes under GDB (`stager-combined-tail.log` in the evidence directory above).


The current native tree also passes all **56 registered CPU tests** after building
the eleven newly registered test executables that were absent from the earlier
selected-target build. The initial invocation reported those eleven as not run;
no missing executable is counted as a pass. The complete rerun passed in 2.77
seconds. Evidence: `cpu-build.log` and `cpu-tests.log` in the same integration
results directory. The normal `ds41-server` executable has been relinked against
the corrected graph implementation; the prepared concurrent-pressure launch
manifest records its new SHA-256. That launch has not yet run.


## Public two-slot MTP sessions and restart evidence

Commit `31448c4` adds a registered random-model test using the public DSpark
session and real paged target transactions. Both that test and the existing
dense-session regression pass under GDB in a normal ABI-matched native build.
The six paged profiles compare accepted/rejected drafts, bounded outputs, q1
fallback and cancellation against isolated references, including cache, feature
and learning-record bytes. Provider detachment and zero final workspace-bank
usage pass. The fix retires head graph allocators on their owning thread; normal
server shutdown joins that thread before destroying the backend. Evidence:
`session-lifecycle-build.log`, `ds41-gpu-dspark-session-lifecycle.log` and
`ds41-gpu-paged-dspark-session-lifecycle.log` in the integration directory above.
These tests do not qualify scheduler/HTTP MTP concurrency or full-model speed.

Commit `036b5f2` strengthens learned-artifact restart qualification. Strict mode
requires a previous run record and a verified local listening process with a
different boot/PID/start-time identity. It authenticates artifacts across runs
and requires the matching expert's resident artifact ID and generation to
advance, alongside appended revalidation/queue evidence. Twelve CPU tests pass.
The stronger qualifier is implemented; an actual full-model cold-process reuse
run remains required.


The current-build concurrent failure is retained under
`~/.cache/ds41-runs/official-integrated/concurrent-admitted/`: `cold-64k/acceptance.json`,
`manual-process.json`, `manual-build-evidence.json`, `manual-current-server.log`
and captured failure metrics. The failed allocation requested 393,224 bytes with
131,072-byte alignment, with 16,509,456 bytes held against a 16,773,120-byte pool.
This is pinned metadata capacity, distinct from the previously corrected native
execution workspace capacity. The unhealthy process was stopped normally; no
unchanged retry or throughput claim was made.


## Current integration boundary

The native server, admitted greedy and sampled DSpark buffers, demand-wait
telemetry and real-engine fixture compile together. Six focused CPU tests pass;
the bounded sampler also passes its exact distribution/draw oracle with heap
allocation forbidden during bounded construction. Dense and public two-slot
session GPU regressions pass.

The real-engine fixture first exposed a missing foreground publisher in test
construction, then a production session-limit bug: a two-token iteration cap
was incorrectly treated as the session's lifetime. Commit `f3c8c41` fixes the
latter without replaying KV. The unchanged six-profile engine fixture now passes
under GDB, comparing real admissions, varying burst caps, q1 fallback,
cancellation, slot reuse, restored prompt prefixes, KV/features and learning
records against isolated q1 execution. Evidence:
`~/.cache/ds41-runs/integrated-native-lifetime/engine.log` and `result.json`.
The sampled extension (`b9f56fa`) also passes in the normal native build under
GDB: all 12 profiles include six greedy cases, four temperature-0.8/top-k-1
cases with exact q1 comparisons, and two top-k-8 lifecycle checks. The latter
do not claim exact stochastic equivalence or output quality. Evidence:
`sampled-root.log` in the same directory. The documented `scripts/check.sh`
workflow passes all 54 CPU tests after the bounded-sampler and demand-counter
changes (`public-cpu-check.log`). These are short random-model tests;
full-model concurrent MTP startup and serving remain unqualified. Launch
validation is being connected to the now-tested runtime and admission path.

The metadata-fixed model retry is preserved under
`~/.cache/ds41-runs/official-integrated/concurrent-admitted/pool-retention-fixed/`.
Its successful stream recalled its own marker. The other stream failed when a
529,379,328-byte host reservation exceeded a bank already holding 17,198,403,584
bytes against a 17,697,382,400-byte capacity, after a trimmed graph retry.
The unhealthy run was stopped normally; its continuation phase was not started.


The startup ownership integration (`a704dea`) passes four focused CPU tests and
all four native GPU cases in
`~/.cache/ds41-runs/integrated-native-startup/`: forced stager retry, the engine
profiles, paged sessions and dense sessions. The forced retry admits HC
preprocessing, invokes peer retirement exactly once at attention allocation,
and preserves exact HC/KV/logits and checkpoint continuation. Independent real
paged-runtime retirement releases 201,527,296 bytes of bank ownership in the
small engine fixture without changing either stream's canonical state.

A metadata-only probe of the official prepared MTP artifact with the actual HIP
buffer type reads 79 tensor descriptors in 0.17 seconds. Backend allocation is
7,949,971,328 bytes; the immutable reservation is 7,949,975,552 bytes (7.404 GiB),
including final alignment and the mapped owner's metadata page. Embedding 5120,
vocabulary 129280, three draft layers and capture layers 36–38 match the target.
The record is copied into the current model-run evidence directory
`~/.cache/ds41-runs/official-integrated/concurrent-admitted/peer-retirement-fixed/`.
That AR2 retry completed: both cold requests pass, while the immediate
continuation pair fails. See the current results below.


## Current full-model concurrency result

The `peer-retirement-fixed` run passes cold two-stream runtime and private-marker
isolation at 65,550 tokens per stream. Reported prefill latencies are 138.10 and
296.45 seconds; the second includes waiting behind other staged work and is not
an isolated compute rate. Both outputs end at 13 tokens, making their reported
3.34/4.74 decode TPS incomplete throughput samples. During the second prefill,
the fenced peer handoff releases 6,519,230,464 bytes of derived graph ownership
and avoids the previous allocation failure without increasing bank capacity.

Immediate continuation then fails a 651,046,912-byte graph-buffer reservation.
The cache's native-free-memory heuristic did not account for retained arenas
mapped into locked host memory. A subsequent short learning request cannot
allocate its staging cache either. The server remains unpoisoned with zero swap,
but is stopped normally after preserving metrics; no learning/publication or
restart-reuse success is claimed from that attempt.

The new constrained GPU fixture catches this retention problem without a model
load. Exact native-arena bank admission is implemented; its first stress run
also exposes a host-metadata allocation before that boundary, which is being
covered by the same LRU policy. The separate bulk-to-MTP component test passes
accepted/rejected cases with actual bulk staging, two capture layers and prefix
restore; that is not a full-model launch qualification.
