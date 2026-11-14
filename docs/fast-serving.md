# Fast serving profiles

One server exposes `ds41`, `ds41-fast-1bit` and `ds41-fast-2bit`. They share model
weights, attention, Engram access, memory admission and the expert worker. This
feature is available in the normal user service; boot autostart remains off.
The implementation is on `feature/fast-serving`.

## Selecting a profile

Use the desired alias as the `model` field in an OpenAI-compatible request:

```json
{"model":"ds41-fast-2bit","messages":[{"role":"user","content":"Summarize this document: ..."}],"max_tokens":500,"stream":true}
```

`GET /v1/models` lists aliases supported by the loaded backend. An unavailable
profile is rejected explicitly rather than silently using full-model policy.
No additional checkpoint download or separate server process is needed.

| Alias | Expert selection | Full-model promotion evidence |
| --- | --- | --- |
| `ds41` | Best currently ready full-model version | Yes |
| `ds41-fast-1bit` | Ready IQ1_S, otherwise resident IQ2/Q2 fallback | No |
| `ds41-fast-2bit` | Resident IQ2_XXS gate/up and Q2_K down | No |

The names describe approximate precision tiers. IQ1_S uses 1.5625 bits/weight,
IQ2_XXS uses 2.0625, and Q2_K uses 2.625 including block metadata. They reuse
existing ggml formats and arithmetic. Activations, KV, attention and the draft
model retain their existing precision. The full model already has an IQ2/Q2
baseline, so the two-bit tier does not universally halve weight traffic.

## Execution and memory

Profile selection is immutable per request and explicit in prefill, gathered
decode and speculative verification. The full and compact descriptor banks
share payload owners; they do not duplicate the entire model. Compute may be
shared where selected payloads actually match.

Fast1 offers bounded samples of routed expert IDs to the background worker.
It prepares IQ1 from authenticated native FP4 checkpoint sources using the
existing quantizer, independently of full-model promotion and calibration
journals. Missing IQ1 versions use resident IQ2 immediately. Source reads,
encoding and payload destruction stay off the inference owner thread. The IQ1
codec is initialized during model startup, before memory admission and HTTP
readiness: its first lookup-table build holds GGML's global context lock and
must not happen behind a live inference request.

Linux pressure controls the shared optional cache. IQ1 preparation accounts for
source, output and scratch. A cold optional native overlay can be retired to
make preparation space while retaining resident IQ2. Descriptor publication is
stream ordered; in-flight leases delay physical reclamation. Pressure can
evict IQ1 and restore its fallback without changing other request policies.

RAM and persisted prefix caches have separate profile domains. Continuations
reuse their own profile's state; identical text from another profile is not
a valid KV cache hit. Expert changes do not rewrite existing KV.

## Qualification and limits

All three aliases passed fresh summaries, cached continuations, simultaneous
cross-profile requests, streamed text, visible reasoning, automatic tool calls
and tool-result continuations. The worker prepared and published 67 IQ1 versions
without eviction, failure, expert demand waits or process swap in the final
capture. Small GPU regressions cover numerical FFNs, bulk/gathered execution,
full-evidence isolation, pressure cancellation and lease-safe replacement.

**The measured profiles did not show a material speedup.** The fresh 4K summary
cases measured about 277–280 prefill tokens/s and 20 decode tokens/s; warmed
Fast1 measured 271 prefill tokens/s and 20.5 decode tokens/s. The warm request
started with only 28 IQ1 versions resident out of 15,360 experts. Most experts
still used the existing IQ2/Q2 fallback. These are compact-selection policies,
not entirely one-bit/two-bit model checkpoints or speed guarantees.

See [the results report](fast-serving-results.md) for the complete tables,
quality screen, concurrency results, fixed scheduling bugs and committed raw
evidence. Summary fact checks are not a general quality evaluation. Forced
schema/tool constraints remain unsupported by the existing adaptive bulk path;
the protocol screen uses automatic tool selection, matching coding clients.

To repeat a fresh comparison, choose a new document identifier shared by the
aliases. The gate rejects accidental prefix reuse:

```sh
python3 tools/qualify_fast_profiles.py --url http://127.0.0.1:8142 \
  --archive-records 128 --run-id NEW_DOCUMENT_ID --require-fresh \
  --output state/qualification/fast-serving/long-summary.json
python3 tools/qualify_fast_protocols.py --url http://127.0.0.1:8142 \
  --output state/qualification/fast-serving/protocols.json
```

The driver records responses, facts, timings and live expert statistics after
each request. Use `--models ds41-fast-1bit` for a separate warm-cache test.
Publication/cache counts establish readiness, not routed IQ1 hit coverage.

[Implementation history](research/fast-serving-implementation-history.md)
records intermediate checkpoints. Its fallback-only timings predate the final
fixes and are not IQ1 performance measurements.
