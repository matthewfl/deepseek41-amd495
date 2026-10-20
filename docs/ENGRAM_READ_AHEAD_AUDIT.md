# Engram read-ahead audit: avoid duplicating an existing overlap

Source-only review of the current Lucebox engine after63e1511 found the proposed
next-band CPU row reader already exists as `Ds4EngramReadAhead` in
`deepseek4_graph.cpp`. It launches before layer0, reconstructs a private hash
history from `context_before` and known prompt tokens, and reads each Engram
layer's bands on one worker. `read_layer` does not mutate the live sequence
history. Existing `read_layer_rows` performs the normal decoder and optional
F16-exactness validation. `LUCE_DS41_ENGRAM_NO_PREFETCH=1` remains in effect;
this is real background row reading, not additional fadvise hints.

The `LUCE_DS41_ENGRAM_READ_AHEAD_BANDS` window also already exists. Unset means
whole-layer read-ahead. Window2 permits current plus one ahead. Window1 prevents
that overlap because `consumed` advances only after apply and its GPU fence.
At8192 tokens, one layer's F32 key buffer is192MiB; two bands are384MiB plus
bounded read staging, indices and metadata. A strict0.5GiB admission policy would
also need to charge those transient structures. This memory saving alone is not
a demonstrated throughput improvement.

The actual blocked-wait telemetry is connected in the qualified layer-scoped
monolithic path:

1. `deepseek4_prefill_layer_major` calls `engram_ahead.wait(band,layer,telemetry)`.
2. `wait` adds steady-clock elapsed microseconds to `engram_read_us`.
3. The backend passes its per-pass `step_tel` into the layer-major call.
4. `add_step_tel` carries `engram_read_us` into the request aggregate.
5. `log_deepseek4_step_telemetry` prints it in milliseconds with one decimal.

No reset discarding this counter was found. In the current
`ds41-adaptive-runtime/records/decode-first-mixed-server.log`, the65553-token
prefill reports161.240s wall,406.56TPS, `engram_read=0.0ms`,
`engram_apply=4161.9ms`. The near-zero wait means the printed worker row-read
sums (~26s) are already hidden, rather than20s of unexploited blocking I/O.
Do not add those worker durations to attention or subtract them from request
wall time. `engram_apply` is GPU computation and a separate possible target.

Historical evidence in `llm-lab/results/DS41_64K_500_10.md` records the bounded
window experiment: after pinning the same numerical vendor algorithm, the
four-band64K trial produced482.7055 prefill /11.1884 actual decode, with all128
outputs equal to the qualified reference. It regressed from the497.67 setup;
the launcher consequently clears the window override and retains whole-layer
read-ahead. An earlier differing-output admission was traced to vendor algorithm
selection, not evidence of a hash/history scheduling error.

Recommendation: do not implement another worker or retry a smaller window as a
throughput optimization now. The existing overlap and wired counters disprove
the proposed ~20s opportunity on this measured request. Preserve the historical
memory-saving option; investigate the measured FFN/attention compute costs for
prefill instead. No new code, GPU experiment or performance claim was introduced
by this audit.
