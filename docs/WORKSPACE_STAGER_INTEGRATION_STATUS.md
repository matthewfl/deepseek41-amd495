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
