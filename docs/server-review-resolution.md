# Serving code review and cleanup — 14 November 2026

The review in `~/ds41-review.md` identified real failure-path and transport
problems, along with a larger set of structural recommendations and repeated
findings. This pass fixes the confirmed defects, separates several serving
responsibilities, and preserves the existing numerical and cache behavior.
It does not claim new throughput results.

The reviewed input is the 725-line DeepSeek review with SHA-256
`2ffeb59070ec6e45831d7eeb2e5266cc0dd377bc93acdea7a406f01532010203`.
Its identifiers below refer to that input, before files were split and line
numbers changed.

## Supported serving path

The native CLI always selects the paged sequence engine, including with one
active sequence. `server_options.h` enables paged attention and disables
agent-turn replay. The native launcher does not install a PFlash drafter or
expose PFlash/FlowKV launch options. Those older interfaces have tests and
callers, so they are compatibility code rather than unused functions that can
simply be deleted.

The original claim of two independent *production DS41* schedulers was therefore
misleading. The serial interface adapter remains available, but native DS41
requests have one execution owner and one paged scheduler. This cleanup does
not introduce another scheduler or alter workspace arbitration.

## Components after cleanup

| Component | Responsibility |
| --- | --- |
| `http_transport.{h,cpp}` | Non-blocking socket reads and writes, request framing, total deadlines, typed read outcomes. No model dependencies. |
| `status_subscribers.h` | Own dashboard sockets and bounded output buffers. Publishing never waits for a reader. |
| `response_writer.{h,cpp}` | Shared token classification, completion accounting, finalization, and API-specific JSON serialization. |
| `compiled_grammar_cache.h` | Cache immutable compiled grammar templates with bounded retention; each request gets independent matching state. |
| `serving_environment.h` | Validate and snapshot supported serving environment settings once at startup. |
| `prompt_preparer.{h,cpp}` | Isolate legacy PFlash/FlowKV preparation, view policies and fallback behavior from HTTP and scheduler code. |
| `scheduler.cpp` | Admission, iteration scheduling and retirement, including an explicit ledger of stack-owned client jobs and exception-safe worker teardown. |
| `http_server.cpp` | Connect transport, request preparation, introspection and execution adapters. |

`http_server.cpp` was reduced from roughly 11,000 to roughly 5,600 lines. This is
separation of responsibilities, not a claim that every remaining function is
small. The legacy compression algorithms retain their behavior; rebuilding
those algorithms into more classes would be a separate change with little
benefit to the supported DS41 path.

## Confirmed fixes

Unexpected scheduler exceptions now stop admission, join preparation/disk-reader
threads, cancel pending admission identities, and release every live, deferred,
queued or draining client. Queue links are detached before notifying clients:
notification permits their stack-owned jobs to disappear immediately. Requeued
PFlash jobs can appear in both the ownership ledger and queue, so emergency
cleanup explicitly deduplicates them.

Both streaming and non-streaming generation now feed the emitter during
inference. Non-streaming stop sequences terminate generation immediately, and
both adapters use the same finalization/accounting code. An explicit stop at
the output cap remains a stop. Buffered tool output uses the actual generation
cap when deciding whether output is truncated or malformed.

Request parsing distinguishes invalid JSON, invalid fields and internal
preparation failures. Internal failures return 500 instead of 400.
`chat_template_kwargs.enable_thinking` must be a boolean. Streaming failure
usage uses the original client prompt count after compression. Unstarted direct
requests rejected during shutdown receive 503.

Socket reads have a 60-second total deadline and generation-independent writes
have a 30-second total deadline. Successful trickle writes do not extend that
deadline. Both use non-blocking sockets; EINTR and short writes cannot bypass
it. Header scanning visits only newly received bytes plus delimiter overlap.
Read outcomes distinguish invalid input, peer close, shutdown and timeout; a
shutdown no longer becomes a spurious 400. At most 128 HTTP handlers can remain
active; excess connections receive a best-effort 503 without blocking accept.

Dashboard subscribers share one owner, retain at most 256 KiB per client and
are capped at 32 clients. Partial frames remain buffered in order. Stalled,
closed or over-budget clients are removed without waiting on their sockets.
The optional tool-check heartbeat also avoids the old 30-second blocking send.
Its response-capture reader is bounded, exception guarded and owns its sockets
through RAII.

Other changes include a shared disk staging slot, checked non-blocking listener
setup, one final-persistence location, startup-cached status HTML, common props
construction, and routing snapshots formatted outside the reservation mutex.
Static discovery metadata is cached while serving-profile availability is
still checked live. Backend memory reports are refreshed on demand at execution
boundaries, at most once per second; HTTP threads consume published snapshots.
Grammar compilation has bounded caching and structured-output schemas retain
key order without parsing the full request twice.

## Finding dispositions

“Advisory” below means a structural proposal, not a remaining demonstrated
correctness failure. In particular, a class-extraction suggestion is not treated
as mandatory merely because the review placed it in its P0 list.

| Review IDs | Disposition |
| --- | --- |
| P0-1 | Fixed scheduler boundary and ownership-safe emergency retirement, including allocation and unknown exceptions. |
| P0-2, P0-48, P0-50 | Fixed live non-streaming stop handling and shared response finalization; removed obsolete token replay. |
| P0-3, P0-33, P0-34 | Fixed error classification and explicit boolean validation. |
| P0-4 | Total bounded non-blocking writes. Native scheduler continues to use its existing buffered, non-blocking generation transport; the serial adapter retains a bounded synchronous write interface. |
| P0-5 | Bounded active handlers and total read deadline. An event-loop replacement for all client threads is advisory. |
| P0-6 | Direct shutdown rejection returns 503; routed requests retain their admission result contract. |
| P0-7 | Fixed original-prompt usage in exception responses. |
| P0-8, P0-51 | Removed the duplicate flush from `run()`; finalization owns persistence after workers and clients stop. |
| P0-9 | Removed dead `if (false)` and made listener non-blocking setup failures real errors. |
| P0-10, P0-52 | One `PrefixCache::DISK_STAGING_SLOT`, with backend capacity checked at compile time. |
| P0-11, P0-28, P0-46, P0-53 | One bounded, non-blocking dashboard subscriber owner; heartbeat pruning and shutdown close share it. |
| P0-12 | Copy routing reservations under the mutex; construct props/status outside it. |
| P0-13 | Advisory for the generic multi-model router. It intentionally copies the endpoint parse before applying model-specific mutations. Native DS41 uses one model and bypasses this retry/copy path. Sharing immutable request payloads would require changing that API, not deleting a redundant copy on native requests. |
| P0-14 | Bounded cache of pristine compiled matchers, independent request states, and one ordered request parse. |
| P0-15 | On-demand, rate-limited reports on the execution owner; clients do not inspect live backend containers. |
| P0-16 | Expensive speculative token-string observation is opt-in through `DS41_TRACE_REQUESTS`; ordinary status publication is non-blocking. |
| P0-17, P0-18 | Supported PPP, tool-prefix and trace knobs are typed and validated once before native model loading. Inactive PFlash settings cannot enable its constructor machinery. Legacy PFlash experiment parsing stays isolated with compatibility code. |
| P0-19 | Native startup passes the validated prefix budget into construction rather than resolving it again. Direct interface construction also checks resolver errors. The original native path already rejected invalid budgets. |
| P0-20 | No defect: `LuceEngine::stop_serving()` explicitly requests stop and joins the worker. Finalization is documented for use after `run()` returns. |
| P0-21 | Tool-check heartbeat no longer invokes a blocking `send_all`; stopping it does not wait through the write timeout. |
| P0-22 | The optional Chat Completions tool-check adapter retains its socketpair bridge. Capture is now bounded and exception-safe. Replacing it with a general in-process response target remains an architectural option; it is not a second execution scheduler. |
| P0-23, P0-41 | Legacy agent-turn replay is disabled by the native paged launcher. Preserve compatibility behavior rather than add an unused background replay scheduler. |
| P0-24, P0-40, P0-47 | Serial cache preparation is a compatibility adapter. Native admission/capture uses the existing sequence-engine prefix protocol. A universal new PrefixLifecycle class is advisory; this pass preserves transactional cache semantics and disk transport tests. |
| P0-25 | Status HTML loaded once at construction. |
| P0-26 | Existing behavior is correct and tested: malformed backend metrics are an internal server error, caught by the client boundary. Do not silently turn invalid metrics into successful empty data. |
| P0-27 | Preserve the wait for borrowed client/model lifetimes. Reads/writes and handler population are bounded; do not destroy the server while an inference owner or handler still references it. A timeout followed by unsafe destruction would introduce a use-after-free. |
| P0-29 | Verified callers close sockets after shutdown rejection, including the in-process bridge. A failed best-effort 503 write is not a leaked fd. |
| P0-30 | Unknown status codes use a neutral reason phrase rather than `OK`; 408 has an explicit phrase. |
| P0-31, P0-32 | Incremental delimiter scanning and typed transport read outcomes. |
| P0-35 | No demonstrated defect: numeric effort is limited to at most three decimal digits before `stoi`, then constrained to 1..100. Existing shared reasoning-policy tests cover aliases, boundaries and invalid values. |
| P0-36 | Output limits already reside in typed `ServerConfig` policy. Preserve explicit client-limit diagnostics and tested clamping behavior. |
| P0-37, P0-38, P0-39 | Legacy preparation/fallback algorithms moved into `prompt_preparer.cpp`, preserving their tests. Rewriting their selection algorithm or eliminating its rollback copy is advisory and outside the active native request path. |
| P0-42 | Scheduler phases remain in one engine-owning loop. Added explicit job ownership and unwind guards rather than introduce another scheduler or split state across loosely coordinated controllers. Further decomposition is advisory. |
| P0-43 | Prompt-policy implementation separated from HTTP, plus dedicated transport, response, configuration and subscriber components. Some shared `http_detail` declarations remain for compatibility tests. |
| P0-44 | The job owns client lifetime; slots own active emitter, token and engine state; drains retain the job until output completes. These are different lifetimes, not interchangeable copies. A larger request-state API redesign is advisory. |
| P0-45 | Extracted the independent responsibilities listed above; HttpServer remains their facade. Full ownership redesign of legacy compression/cache members is advisory. |
| P0-49 | Response serialization and errors share `SseEmitter`, `response_writer` and `response_error`. Scheduler error emission uses its active emitter; exception fallback uses a fresh terminal error emitter only when that state was lost. Preserve that distinction. |
| P0-54 | Model-table lifetime guard stops partially started workers and clears borrowed routing entries on return or startup failure. |
| P0-55 | Single `props_json()` composition used by direct and routed introspection. |

| Review IDs | Disposition |
| --- | --- |
| P1-1, P1-2, P1-3 | Covered by non-blocking dashboard delivery, requested memory snapshots and opt-in draft observation. |
| P1-4, P1-5 | Covered by bounded grammar caching and single ordered parsing. |
| P1-6, P1-7 | Multi-model copy remains an explicit compatibility boundary; expensive routing formatting no longer holds reservations locked. |
| P1-8 | Live supported flags resolved once. Legacy compression experiment flags remain in their isolated path. |
| P1-9, P1-10 | Legacy compression/serial cache work is isolated; no new worker or algorithm change added for inactive native features. Operational cache diagnostics are retained. |
| P1-11 | Full message serialization for serial request inspection is opt-in through `DS41_TRACE_REQUESTS`. Native scheduler does not perform that legacy dump. |
| P1-12, P1-13, P1-14 | Total write deadline, incremental framing, startup-cached HTML. |
| P1-15 | Static model catalog cached; live profile availability overlaid per request so discovery remains correct during initialization. |
| P2-1, P2-2, P2-3, P2-4, P2-5 | Structural separation and lifetime distinctions documented above. No new generic scheduling framework; retained compatibility methods are not claimed to be native DS41 hot paths. |
| P2-6 | Typed startup snapshot for supported serving flags. |
| P2-7, P2-8, P2-9, P2-10 | Shared staging constant, subscriber owner, one persistence location, removed dead listener branch. |
| P2-11 | Updated transport, observation and memory-report comments to match implementation. |
| P2-12 | Expensive message/draft traces are opt-in. Retained operational per-request/cache log formats because benchmark and qualification tools consume them. Replacing that logging schema is advisory. |

## Validation

The regression suite exercises the real HTTP parser, scheduler, cache and API
serializers with only numerical model execution replaced by fixtures. New
coverage includes live/deferred/raw-queued failures under allocation and unknown
exceptions, non-streaming stop behavior, type validation, partial dashboard
frames, backpressure, transport deadlines, fragmented headers, grammar cache
isolation and strict environment parsing.

A broader CPU run also exposed an old test-only double free: the DSpark graph
sizing fixture manually freed resources whose cache object already owned their
RAII teardown. Removing that obsolete fixture destructor allows all twelve
sizing cases to execute. Production graph teardown was already correct.

Final validation:

- Native `ds41-server` build passed with 32 build workers.
- All 155 tests carrying the `cpu` label passed (18.70 seconds elapsed).
- The HTTP lifecycle suite passed with allocation/unknown-exception failures
  across live, deferred and raw queued clients.
- Transport, subscriber, grammar-cache and environment regression tests passed.
- `git diff --check` passed.

No model weights, quantization formats or GPU numerical kernels changed in this
cleanup. These results establish serving/control-path regression coverage;
they are not a new full-model quality or throughput qualification. The running
service was left available throughout validation; no production requests were
used as tests.
