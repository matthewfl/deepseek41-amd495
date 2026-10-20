# Workspace and resumable prefill integration, 2026-10-20

The serving branch now contains the mandatory-workspace bank foundation
(`86e8bd1`, `def26e4`) and isolated resumable-prefill/journal proofs
(`89dcc7c`, `44c5538`). These changes do not enable production staged prefill.

The bank subdivides the already admitted diagnostic 8 GiB / normal 16 GiB
workspace. Cached physical allocations retain their charge until actual free.
Actual-free receipts cannot be consumed twice, and materialized allocations
whose owners disappear without a free notification poison admission rather
than manufacturing capacity. Permanent MTP, separately admitted private
quality workspace and persistent sessions retain their separate budgets.

Root independently compiled and ran `adaptive/prefill/check_workspace_bank.cpp`
with `g++ -std=c++17 -O2 -pthread -Iserver/src`. All three test groups passed,
including eight-thread admission/receipt contention and pinned-owner lifetime.
This tests accounting contracts, not GPU allocation coverage.

The agent's GPU evidence in `adaptive/prefill/component-proof.json` covers two
actual DS4.1 layers, 64 synthetic input rows, compression ratios 1 and 2, and
three ordinary decode forwards on another cache interleaved between layers on
the same backend/scratch. Nonzero HC and logits match uninterrupted execution;
raw/compressed/index KV and compressor state also match. A separate tentative
journal test covers cancellation and merging without rewinding intervening
decode evidence. Unsupported CPU-HC/device-residual handoff is rejected.

Remaining gates are production physical allocation hooks and pinned metadata,
the capture-only FFN operation, full resumable ownership/cache transfer, and
cross-layer journal identity validation. Production staging must remain closed
until coverage is complete. Neither these component tests nor previous serial
HTTP session tests establish fair concurrent serving or current integrated
64K throughput of 500 prefill / 10 decode tokens per second.

Before the next full-model run, also fix the idle-worker regression observed
in the recorded 40-request campaign: samples were offered but no idle
evaluations occurred. Periodic owner maintenance currently acquires ordinary
foreground activity and changes the generation used by the worker's idle
dwell timer. A real-worker CPU reproduction and cancellation-safe repair are
in progress; simply extending the quiet wait is not sufficient evidence.

## Follow-up integration

Serving582d4f0 closes stager/prepaid allocation after coverage withdrawal;
root reran the bank fixture successfully. Serving0ea0077 validates complete
prefill journal provenance against retained per-layer epochs and common request,
position and cadence. Different layer epochs remain allowed, supporting actual
publication between yielded slices rather than forcing a global frozen epoch.

Servingefed844 installs the physical pool/native graph allocation provider and
strong private-quality quota ownership. Root independently ran its CPU fixture
successfully, including actual mmap/mlock/free lifetime and refusal to detach
while tickets remain. Agent production syntax and isolated HIP allocator builds
pass. A full dependent build is still required because the backend layout changed.
Coverage remains partial: foreground host/direct allocations, generic opaque
enforcement and pinned wrapper bookkeeping still need work. Staging stays closed.

Controlf0c442f adds `tools/check_concurrent_streams.py`: explicit local HTTP
opt-in, 1/2/4 requests, at most600seconds, retained SSE content-event timestamps,
and a gate requiring every stream to emit multiple content events before the
first completes. CPU checks reject a serially queued trace, excessive gaps and
missing DONE, and exercise parsing against a real local concurrent SSE fixture.
This is a future serving qualification tool; no actual model concurrency result
is claimed. SSE event count is deliberately not reported as token throughput.
# Integration update — 2026-10-20

Latest actual GPU evidence: native `62d5d6e` passes the executor oracle for compression ratios1 and2, with two layers, six experts and64 actual rows. It proves first-slice device HC initialization without the old640MiB host vector, cancellation/rebegin, unchanged global journal after cancellation, exact state/journal agreement, strict D2D paged import and matching nonzero gathered continuation logits. Proof source/logs/frozen-library manifest are committed in native `d85853a` (`adaptive/prefill/stager-executor62-manifest.json`). This does not cover actual Engram I/O,384-expert optimized dispatch,HTTP scheduling or64K throughput.

The previously missing first-slice device initialization is fixed using the existing GPU repeat kernel, with an extra provider-ticketed160MiB input at8192 rows; no new numerical kernel was written. Missing admitted HC/Engram transport now fails before pageable fallback. Subsequent source changes still need their own coherent build/runtime qualification. Gathered numeric upload arenas and continued-request paged KV reuse remain active integration work, so full production coverage is not asserted.

Actual calibration is also now sufficient for an offline comparison: [EXL3 result](EXL3_ACTUAL_EXPERT_EQUAL_STORAGE_RESULT.md) measures59.4% lower local heldout weighted-FFN error at10.65% smaller storage. This is one expert/four heldout rows/two requests, with stored-artifact reload verification; it is not full-model approval or a native preferred-codec publication.

Earlier checkpoint `111bb86` built successfully, including the admission-gated bulk stager, pinned opaque GGML controls, qualified per-layer metadata ownership and same-device paged-cache import. The latter replaces pageable whole-plane readback on the strict adaptive path; unsupported placement fails explicitly. Executor/import/cancellation GPU qualification was pending at that checkpoint; the later limited oracle above supersedes that status. Production full-coverage admission remains closed, and integrated64K throughput is unproven.

The complete 303-step integration build passed; a subsequent incremental build caught a missing standalone backend declaration include, fixed in `111bb86`, and then passed. Frozen executable, libraries and static archive for the executor test are in `/home/llm-server/ds41-lucebox-serving/adaptive/build-pinned-import-111bb86`, with a source/hash manifest. The decode agent is preparing the real random-weight executor/cache/logit oracle against that archive.

Separate calibration qualification is running the preserved `8fd65e1` executable (before the later per-layer metadata/import patches), with stratified sample retention and an unchanged 512MiB quality budget. Its owned process, observer and memory-guard handles are recorded in `records/native-stratified-8fd65e1-execution.json`. No result is inferred from successful launch. The preceding 06dcb59 campaign completed 32 requests at median strict short-context decode 12.8767TPS, but produced zero qualifying exports; raw evidence and verified shutdown are recorded separately. The worker's heldout-eviction fix passed independent CPU execution, retaining 16 training and four heldout rows from both heldout request identities.

