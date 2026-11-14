# Fast serving profiles

One server exposes `ds41`, `ds41-fast-1bit` and `ds41-fast-2bit`. They share model
weights, attention, Engram access, memory admission and the expert worker. This
feature is undergoing final real-model qualification on `feature/fast-serving`.
The normal user service now uses the updated build; boot autostart remains off.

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

## Qualification status

Small GPU tests cover profile-selected FFNs, bulk and gathered execution,
accepted/rejected speculative transactions, cache isolation, promotion journal
isolation, asynchronous IQ1 preparation, codec bytes, pressure cancellation and
lease-safe retirement. The worker regression additionally begins with a
native-filled optional cache and proves first IQ1 publication without altering
full-model load/publication counters.

The first real HTTP smoke suite passed summary fact checks for all three
aliases, continuations and concurrent requests. It exposed a capacity bug:
Fast1 published no IQ1 experts and remained on IQ2 fallback. Those results are
not evidence of IQ1 speed or quality. The capacity and reserve-only replacement
corrections pass their GPU regressions. Real requests have published IQ1 versions and all three aliases
passed streamed text, visible reasoning, automatic tool calls and tool
continuations. Fresh-prefill and warmed-IQ1 performance qualification remains
in progress; no IQ1 speedup is claimed yet.

The qualification driver is `tools/qualify_fast_profiles.py`. For example:

```sh
python3 tools/qualify_fast_profiles.py --url http://127.0.0.1:8142 \
  --archive-records 256 --run-id NEW_DOCUMENT_ID --require-fresh \
  --output state/qualification/fast-serving/long-summary.json
```

It records responses, factual checks, timings and before/after runtime metrics.
Check `fast_experts` publication/cache statistics when interpreting Fast1 results.
A successful response alone does not prove IQ1 execution. Tiny smoke prompts
are functional tests, not sustained prefill measurements. Summary facts are a
limited quality screen rather than a general model evaluation.

Remaining work is final fresh-prefill, warmed-IQ1 and protocol qualification
on the normal service endpoint. The protocol
screen uses automatic tool selection, matching existing coding clients. Forced
schema/tool constraints remain unsupported by adaptive bulk admission; this is
an existing full-model limitation as well.

Real longer-document testing exposed two further issues: fast counters could
lag in the HTTP owner snapshot, and reserve-only pressure paused IQ1 preparation
even when it could replace optional native payloads within the episode's entry
footprint. The corrections pass real IQ1 publication and the protocol suite.
No growth beyond that footprint is permitted during reserve-only replacement; actual host
pressure still cancels work. A follow-up cache regression retains three IQ1
experts together rather than repeatedly evicting the sole prepared version
while cold optional native overlays remain. It checks the physical ceiling
throughout replacement. Queued-request tests additionally force a READY version
and a subsequent preparation deficit to coexist. Ready publication precedes new
capacity work, and each owner tick recomputes the deficit from actual physical
credit. This prevents publication starvation and unnecessary native eviction.
The worker and native profile engine regressions pass together in 11.49 seconds.
The earlier fallback-only runs are not IQ1 measurements.

[Implementation history](research/fast-serving-implementation-history.md)
records intermediate checkpoints and detailed test receipts.
