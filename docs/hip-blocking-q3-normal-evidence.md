# Blocking q3 normal qualification (2026-10-24)

Completed `~/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-blocking-v1` passed functionality/GDBexit0,14:12:52.482261Z–14:20:38.309619Z. Prefill512.3939TPS passed500; cold decode15.1401 and continuation16.8607TPS both missed17, so the goal remains false. All17 reused settings match the normal reference, including exact indexer, strict ratio1 and unchanged reference precision flags. Startup explicitly verified device0 previousflags1→requested4→actual4. All four recorded binary/library SHA256 values match current files.

Timed cases were uninstrumented: perf startup follows continuation's end by8.547ms, its first sample follows by223.959ms, and the maintained analyzer found0samples in warmup/cold/continuation. No SDK launcher or SDK-visible stack exists. All391samples belong to the post-timing diagnostic. Its recorded SIGINT/exit-2 flush is readable with no forced kill; GDB exits0.

Process swap is0 in ready/timed/final snapshots and proc status. Ready owner snapshot is invalid/absent, not a measured0. Timed/final valid owner snapshots show56publications,49hot versions,921231360hot bytes,0load failures. Pressure is moderate reserve-only, severe=false/blocks_admitted_maintenance=false; small PSI averages0.08timed/0.02final were observed. Final12captures/127replays/0fallbacks include the extra diagnostic request and must not be called timed-only counts. Continuation retained65663cached tokens with9new prefilled tokens.

## Actual CPU effect

The no-SDK post-timing native diagnostic ran61rounds in9.980202seconds with361samples. Application-owner TID1551663 contributes163samples, approximately0.165user CPU core, versus969samples/10.587028seconds (0.924core) in the normal-wait reference. HSA/background remains approximately0.200core versus0.203core. Only40samples contain application synchronization stacks now,35under fused target compute; the reference had773fused target and55draft wait samples. This supports a substantial reduction in CPU busy waiting, **not removal of GPU execution or a guaranteed decode gain**. Different rosters, acceptance and operating conditions prevent isolated throughput attribution.

Sparse cold decode power samples average5.191Wcore/51.376Wsocket with1753MHzgfx (9samples), versus7.508Wcore/51.588Wsocket/1666MHzgfx in the previous reference (10samples). These are1Hz observations, not a controlled power/clock comparison.

## Exposed Engram dependency

The new actual-retirement summary reports milliseconds per speculative round:

| Phase | Worker READ | Exposed WAIT | Full input/set | Set excluding WAIT |
|---|---:|---:|---:|---:|
|Cold,53rounds|9.423509|6.032962|10.848472|4.815509|
|Continuation,24rounds|3.754667|1.819083|6.756292|4.937208|
|Post-timing diagnostic,61rounds|10.717361|6.656295|11.633984|4.977689|

READ includes hashing, scheduling, row reads/decode and overlapped work; WAIT is the later join delay exposed to the consumer. READ cannot be added to WAIT or round wall time. Set excluding WAIT still includes uploads/bookkeeping and is not pure CPU arithmetic. The approximately6ms cold exposed wait is concrete, but its elimination alone would not close the cold17TPS gap.

The compact measurement JSON contains exact clocks, source/reference hashes, all strict settings, owner/pressure snapshots, CPU counts and native summary values. This audit only reads completed artifacts: no GPU/build or new performance test was run while the hardware Performance-button confirmation was pending.
