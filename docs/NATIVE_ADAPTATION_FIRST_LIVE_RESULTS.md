# First native adaptive-serving campaign

2026-10-20. Native source `78c67976685e613de94aa9a4c003026fbc884c42`.
The complete goal remains unfinished. This campaign establishes actual native
activation capture, idle candidate generation, source-bound persistence and two
owner publications. It does not establish full-sequence quality or64K throughput.

44 HTTP requests completed successfully, including24 initial128-token requests,
16 additional96-token requests with distinct prompts, and short follow-ups.
Requests used a512-token configured context and typically51 prompt tokens.
Continuous foreground work suppressed idle evaluation. On idle, the server froze
older validation cohorts; later independent requests supplied fresh cohorts.
The actual worker then generated IQ2_XXS gate/up andQ2_K down projections from
the official released FP4 experts, using sampled activation importance.

| Layer/expert | Current heldout incumbent→candidate NMSE | Older heldout incumbent→candidate NMSE | Relative error reduction current/older |
| --- | --- | --- | --- |
|0/238 |0.131618→0.073667 |0.141629→0.088819 |44.0% /37.3% |
|1/5 |0.106333→0.068146 |0.115954→0.068135 |35.9% /41.2% |

These are local weighted-FFN errors against official released-encoding expert
arithmetic, not answer accuracy. Both artifacts explicitly retain
`quality_approved=false`. BF16 prefill arithmetic diagnostics also improved, but
those diagnostics still require a corresponding native-kernel oracle; they are
not an additional completed quality gate.

The first candidate was saved and queued, then applied at the following request
boundary. The second initially encountered the shared pinned hot-tier capacity
limit. It was not overallocated: its saved artifact was discovered and evaluated
again during a subsequent idle pass, then queued after space became available.
A later successful request logged `compact_published=2`, `failed=false`.
This is **same-process artifact reuse**, not proof of reuse after a server restart.
Capacity pressure is currently logged as a maintenance error; it should be
classified as a retryable deferral.

The last logged counters were57 idle evaluator invocations,3090 records offered,
1070 capture drops and two compact publications. Invocations include cohort
checks; they do not mean57 completed quantizations. Bounded capture drops are
expected under the small bank and journal limits and remain worth improving.
Detailed cohort-wait diagnostics and HTTP worker metrics were added to the next
source revision; they were not present in this campaign executable.

Median strict decode-forward rate was13.15 tokens/s across42 requests with at least
32 outputs, counting output_tokens−1 forwards divided by reported decode time.
This is a short-context observation, not the required64K decode qualification.
Small51-token prefills had substantial fixed costs and must not be compared to
the500TPS64K target. No MTP execution, continued-session cache or multi-stream
acceptance is claimed here. Concurrent source syntax checks during part of the
campaign also make this an integration campaign rather than a controlled speed
comparison.

Both independent guards preserved16GiB minimum available-memory thresholds,
observing minimum27.42GiB and27.47GiB and sending no signals. Sampled process swap
was zero. The server was stopped intentionally withSIGTERM and exited0 before
any rebuilding. Exact binary and four library hashes were recorded; copies are
preserved under `~/ds41-lucebox-serving/adaptive/build-native-first-78c6797`.

Evidence: `records/native-adaptive-first-results.json`, source-bound sidecar
manifests `records/native-adaptive-sidecar-*.json`, complete server log,
request JSONL files, guard records and native `adaptive/serving-tests/full-build-manifest.json`.
Actual weight payloads remain in `cache/native-expert-sidecars`; payload hashes
and byte counts are in the results JSON.

Next required evidence includes fresh-process artifact revalidation/publication,
true incremental full-sequence comparisons before/after adaptation, rollback,
quality-worker interruption, bounded pinned session state, severe-pressure
reclaim/recovery, native MTP,1/2/4 streams and integrated64K ≥500/10 qualification.
