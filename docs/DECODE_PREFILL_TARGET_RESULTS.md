# 64K decode and prefill target results

2026-10-20. Engine source `693305c6c6f853c291c68702363d06bc8ab625a7`,
with immutable executable and four copied GGML libraries recorded in
`records/decode-first-combined-build-manifest.json`.

## Measured result

Two independent fresh-server runs pass both requested speed thresholds:

| Test | Fresh prompt tokens | Generated tokens / actual decode forwards | Prefill | Strict decode |
| --- | ---: | ---: | ---: | ---: |
| Combined candidate | 65,553 | 512 / 511 | **513.511 tokens/s** | **11.7718 tokens/s** |
| Fresh-server confirmation | 65,553 | 128 / 127 | **520.292 tokens/s** | **11.9289 tokens/s** |

Prefill took 127.6565 seconds; decode took 43.4088 seconds. The request finished
in 171.1095 seconds, within the ten-minute cap. Cached input tokens were zero.
Strict decode excludes the first output sampled from prefill logits. The confirmation took 125.9928 seconds for prefill and 10.6464 seconds for
decode; the complete request took 136.6784 seconds. Both have zero cached tokens.

Earlier comparable live configurations reached 445.82/11.668 and
484.56/11.765 prefill/decode tokens/s. The combined candidate removes another
7.6284 seconds from the latter prefill, without a meaningful decode regression.
These comparisons share the compact checkpoint and prompt, but background expert
upgrades and GPU clocks can vary; do not assign the entire delta to one kernel.

## Changes that closed the gap

1. The live policy avoids repeatedly scanning all 15,360 experts for every
   pending candidate. Bounded candidate/victim indexing removed the earlier
   decode regression and restored more than ten tokens/s.
2. Existing IQ2/Q2 MMB kernels prefetch packed weights and avoid decoding unused
   portions of IQ2 blocks. Optimizer dispatch now respects the admitted MMB path
   instead of capturing it in a slower MMQ fusion. This brought prefill to 484.56.
3. The combined candidate adds a scoped paired IQ2 MMB gate/up path, with a tuned
   128-row large tile and no measured scratch spill in that variant.
4. HC-pre borrows a read-only activation input; HC-post binds its canonical
   residual boundary. This removes redundant device copies rather than changing
   the HC arithmetic. Actual-builder random-data tests are bitwise matching,
   including buffer canaries, alternating input owners, small fallback shapes,
   capture replay, stale private-arena rejection and partial failure handling.
   Borrowers/captures retire before the owning arena is resized or freed.
5. A separately admitted 16 MiB pinned metadata arena holds the critical registry
   and policy containers. Allocation failure is explicit; there is no silent
   pageable fallback. This pinning is a residency correction, not the claimed
   source of the prefill speedup.

Component measurements and source rationale are in `HC_COPY_SOURCE_REVIEW.md`,
`HC_POST_BORROW.md`, `PAIRED_IQ2_SOURCE_REVIEW.md`, `PINNED_OWNER_STATE.md` and
`FFN_REUSE_SOURCE_REVIEW.md`. The previously collected full profile remains a
profile of the earlier policy engine, not a newly captured profile of this build.

## Residency and disk IO

All 40 × 384 routed experts retain executable compact gate/up/down representations.
Official native FP4 replacements are additive and bounded to 256 MiB. Only the
worker reads their payloads. Inference selects a replacement only when its full
payload is ready; otherwise it uses the resident baseline. Owner-stream publication
and event/lease retirement protect in-flight kernels. Independent source review
found no ordinary expert-demand disk wait in this path.

The first combined run sampled zero process swap across 241 samples. The minimum
sampled MemAvailable was 16.231 GiB; the independent guard observed 16.134 GiB,
above its 15.4 GiB threshold, and sent no signals. This threshold preserves the
unexecuted 7.4 GiB MTP reservation plus 8 GiB host reserve. Critical policy metadata
adds exactly 16 MiB of locked storage when initialized. HIP device weights and the
explicitly locked CPU embedding have separate residency/accounting mechanisms;
VmLck alone does not describe the GPU allocation footprint.

This is not a guarantee that every process allocation is pinned. Source-index,
JSON, driver and unrelated heap objects remain outside the critical metadata
arena. Nor is it a guarantee of IO-free inference overall: Engram lookup remains
NVMe-backed, and can synchronously wait for its data. The no-demand-IO guarantee
above applies specifically to runnable routed experts.

The confirmation also sampled zero process swap across 199 samples. Its minimum
sampled available memory was 15.644 GiB; the independent guard observed 16.221 GiB
and sent no signals. Short troughs differ between the two independently timed
samplers. All owned benchmark processes terminated cleanly, and the GPU lock is
released. No additional root packages or settings were required.

## What remains incomplete

- The monolithic baseline cannot physically release individual cold experts.
  Pressure can stop promotions and demote optional hot versions; the complete
  severe-pressure baseline eviction/recovery design still needs implementation.
- Native hot upgrades currently support ordinary single-token decode. Batched
  verification/MTP with active upgrades is rejected, rather than silently unsafe.
- MTP is reserved, not running. These rates contain no speculative speedup.
- The resident checkpoint uses IQ2/Q2 compact experts, not an approved equivalent
  of official precision. IQ2 prefill changes activation arithmetic from Q8_1 MMQ
  to existing BF16 MMB. Dense prefill is inherited approximate behavior. Broad
  quality, native attention quantization equivalence, long-context correctness,
  idle requantization and concurrent-stream qualification remain separate gates.
- This is a Lucebox-derived experimental engine, not a completed independent
  adaptive runtime or a validated performance result for the Python reference.

## Reproduce manually

From `/home/llm-server/ds41-adaptive-runtime`:

```sh
DS41_PROFILE=bootstrap-combined DS41_DEBUGGER=none \
  scripts/start-lucebox-decode.sh
```

It binds `127.0.0.1:8142`; stop with Ctrl-C. No service or autostart is configured.
The profile selects the immutable executable, matching libraries and qualified
feature flags. Startup admission may reject insufficient available memory.
Direct launch is explicit because debugger overhead consumes limited headroom;
small component/failure tests used GDB. GPU jobs share the suite flock.

Raw qualification evidence: `records/decode-first-combined-*`; fresh confirmation:
`records/decode-first-confirm-*`. Library hashes were checked against actual process
mappings. The acceptance audit derives rates from unrounded timings.
