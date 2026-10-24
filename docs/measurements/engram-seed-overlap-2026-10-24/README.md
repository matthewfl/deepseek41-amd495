# Optional known-seed Engram read overlap

`LUCE_DS41_ENGRAM_SEED_READ_AHEAD=1` starts the known pending seed's two Engram reads before the MTP block. Default is off. The current gathered verifier otherwise starts both full-cohort reads only after drafting and waits for them before graph execution. The latest shared-map qualification reports approximately10.96ms exposed Engram wait per cold round; this implementation has **no measured full-model wall gain yet**. Reading the remaining two q3 lanes may still have similar random-I/O latency, so neither complete hiding nor a one-third saving is claimed.

The single existing per-runtime `PagedEngramWorker` performs the early seed job and is reused for the later cohort. There is no additional worker thread or stack, GPU operation, event wait, graph split, replay-key change, target arithmetic change or new approximate proposal. At verification, a valid seed supplies lane0 of the unchanged `[layer][lane][key]` layout. The ordinary consecutive reader hashes/reads only the suffix after putting the seed into its private context. Heterogeneous or invalid proof cases retain the complete cohort read.

A fresh public target hook validates current slot generation and position before starting. Reuse checks runtime identity, token, position, slot, and the entire64-entry position/token history snapshot. The worker owns snapshots, immutable runtime, admitted destination and reader leases through completion. Seed completion never publishes history. The subsequent ordinary successful cohort finish publishes exactly the same speculative history as before; the existing target round controls final commit/rollback. Failed seed reads or proof mismatches fall back to the complete read. Failed suffix reads publish no history. Session RAII drains on every exit, target cancel is idempotent, and runtime destruction/graph eviction drains before retiring seed storage.

One dedicated payload/reader owner is allocated **per serialized gathered runtime**, not per cached graph. It contains `2*24*256*sizeof(float)` key bytes plus `DeepSeek4EngramReadScratch::required_bytes(1,2,24)`, with the existing `NumericUploadLayout` alignment/page charge. Its actual allocation obtains an existing mandatory-bank `HostGraphBuffer` reservation, is locked by `PinnedGraphMetadata`, and is included conditionally in the serialized paged-verifier mandatory sizer. Allocation denial leaves the unchanged read path. No bank/pinned-pool cap or future-prefill credit is increased. Evicting gathered graphs drops this reproducible optional seed owner after joining its reader.

Telemetry changes interpretation when enabled: `engram_read` sums seed-job and late-job elapsed read durations, including work overlapped with drafting. `engram_wait` sums exposed waits when consuming seed and the late cohort. Therefore READ is not a new contiguous critical-path duration and should not be compared to WAIT as if both represented one late worker span. A terminal `[ds41-engram-seed-summary]` records started, reused, mismatches, failed and cancelled jobs without a per-round dump.

## Validation

The actual temporary-file Engram CPU fixture passed. It compares against independent serial `prepare` output and history for q1/2/3/5 over24 rounds per width, including ring wraparound. It verifies the early seed uses two table batches and the late job uses zero batches for q1 or two for q2/3/5, rather than re-reading the seed. Additional cases reject each runtime/token/position/slot/history mismatch; exercise seed I/O failure, cancellation/idempotent drain, successful seed followed by suffix I/O failure, and exact complete-read fallback after errors. All final physical admission is refunded. Terminal counters:104started,97reused,5mismatches,1failed,1cancelled. Existing heterogeneous/passive-lane, read-thread, busy-rejection, failure and upload-retention checks still pass.

`deepseek4_dspark_spec.cpp`, the production public bridge and the public session test all pass independent C++ syntax checks. The public session fixture now wraps the real bridge to assert known-seed identity/position at verification and that every start is drained across reject-all, q1 fallback, interleaved slots and cancellation. That GPU fixture has not been executed on this leaf yet; it does not claim numerical Engram coverage absent from its small target. The temporary-file fixture supplies numerical Engram coverage separately.

Build/test work used exclusive `/home/llm-server/.cache/ds41-gpu.lock`, linked root backend libraries read-only and did not load a model or run GPU kernels. Raw CPU log: `~/.cache/ds41-runs/engram-seed-overlap/fixture-final.log`; syntax log: `syntax.log` in that directory. Root should rebuild and run maintained targets `ds41-gpu-gathered_upload_retention` and `ds41-gpu-paged-dspark-session` before normal qualification.

## Integrated validation

Root integrated the implementation as `d29ae1b`. Full server build and both
maintained fixtures passed with `DS41_ENGRAM_SEED_VALIDATION=1`. The actual
Engram retention fixture reproduced104 starts/97 reuses/5 mismatches/1 failure/
1 cancellation, exact serial keys and history, and final admission refund. The
public serving-session fixture passed its seed-hook/drain assertions through
real paged target verification, cancellation and reused slots.

Logs: `~/.cache/ds41-runs/engram-seed-integrated-build.log`,
`engram-seed-integrated-retention.log`, and`engram-seed-integrated-session.log`.
These establish correctness/lifecycle coverage; the full-model throughput
qualification remains outstanding. The next run enables seed reads with native
replacement disabled to isolate the I/O-overlap change.
