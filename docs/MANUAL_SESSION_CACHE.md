# Manual bounded session-cache settings

The manual launcher remains foreground-only. Defaults retain0prefix-cache slots; nothing starts automatically. Existing historical performance profiles/binaries remain preserved. Session qualification requires an explicitly selected current adaptive-serving binary and its matching immutable libraries, rather than silently using an older profile build that lacks the pinned snapshot quota.

For the next short-context cache test, add these settings to the normal selected-build launch environment:

```sh
export DS41_ENGINE_BINARY=/absolute/path/to/preserved/current/luce_server
export DS41_ENGINE_LIBRARY_DIR=/absolute/path/to/preserved/current/lib
export DS41_PROFILE=bootstrap-combined
export DS41_CONTEXT=512
export LUCE_DS41_SHORT_CONTEXT_DIAGNOSTIC=1
export DS41_PREFIX_CACHE_SLOTS=2
export LUCE_DS41_LIVE_SESSION_CACHE=1
export LUCE_DS41_SESSION_SNAPSHOT_MIB=32
# Include the chosen quality teacher/hash/runtime identity and sampling settings
# from the run manifest when testing the integrated adaptive quality path.
/home/llm-server/ds41-adaptive-runtime/scripts/start-lucebox-decode.sh
```

The wrapper validates0..8slots, requires an explicit positive snapshot budget when slots are enabled, forwards that same value as the HTTP prefix-cache MiB bound, disables disk and prefill checkpoint caches for this mode, and enables the live session alias unless explicitly overridden. Native startup admits the pinned payload quota separately; quota/pressure refusal must fall back to a cold request, without pageable snapshot fallback. Slot count is checkpoint capacity, not guaranteed one-slot-per-user-session: inline ancestors and generated turns can coexist.

The initial512-token/32MiB/two-slot configuration is a qualification setting, not a64K memory claim. Actual snapshot geometry at64K requires approximately206/412/823MiB for1/2/4payload slots withoutMTP, or214/427/853MiB with3MTPfeature layers, plus possible transient import and small host metadata. Use admission and real reuse tests before enabling those larger quotas. Source sizing alone does not establish concurrent64K throughput.

Immediate same-session continuation can reuse a live alias without copying. Switching to another session needs bounded pinned materialization before mutation. The latter path is being fixed and tested; no live A→B→A success is claimed here yet. Expert precision upgrades must not change KV storage dtype or invalidate a compatible session just to force exact-token reproducibility.

For two retained conversations, prefer four slots with64MiB in the512-token no-MTP diagnostic; the HTTP manager may keep both an inline ancestor and the generated-turn checkpoint, and restoration may need transient room. Four retained conversations can require eight slots; slots and active generation streams are separate limits. The current adaptive execution owner still runs only one generation at a time. Concurrent HTTP arrivals queue; fair interleaved generation remains an explicit implementation requirement, not an existing feature.
