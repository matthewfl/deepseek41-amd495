# Current MTP-only requantization feasibility

Metadata-only inventory of prepared `ds41-mtp-native-v1/model.gguf` (79 tensors), excluding the separately shared BF16 target vocabulary head:

| Native format | Tensors | Bytes |
|---|---:|---:|
| MXFP8 dense | 25 | 582,303,744 |
| MXFP4 experts | 9 | 7,219,445,760 |
| BF16 norms/Markov/router | 20 | 136,418,304 |
| F32 HC/bias | 25 | 11,799,436 |

Total7,949,967,244 bytes (7.404GiB). Converting only dense MXFP8 to Q4_K gives317,620,224 dense bytes, saving264,683,520 bytes (~252.4MiB). This cannot explain a multi-GiB residency improvement. Additionally converting all experts MXFP4 to Q2_K gives4,459,069,440 expert bytes, saving2,760,376,320 bytes. Combined saves3,025,059,840 bytes and yields4,924,907,404 tensor bytes, consistent with upstream's4.9GB description.

Fresh read-only upstream refs were fetched without changing checkouts:

- Lucebox `183b7c38be873ff13f6c2c9bc1dbdad288c93d49`, ref `refs/remotes/audit-20261023/HEAD` in `llm-lab/src/ds41-review/lucebox`.
- Gufo `5c8bb390a40ef7d4482a1112d7b1e3c903003215`, same ref in `llm-lab/src/gufo`.

Lucebox's new DS41 Q2_K/Q4_K published drafter uses unchanged DSpark/head/verification compute sources versus the existing local baseline; no new activation/reference arithmetic fix was found. Its advertised48.7TPS uses R9700 plus192GB495, not this single-device configuration. Gufo's DS4 delta changes placement, EOS handling, and chat/tool support, not dense/expert kernels. No external weight download was started.

The existing runtime supports standard Q4_K/Q2_K tensors. GGML exposes native dequantizers, `ggml_quantize_chunk`, and GGUF metadata-copy/type-change APIs, sufficient for a small streaming utility without a new engine format. There is no ready standalone native-GGUF requantization CLI in this repository. A first dense-only conversion is bounded; full expert conversion decodes/quantizes13.6billion values and should not be described as a few-second operation without measurement.

Existing `tools/replay_draft.cpp` already loads one MTP checkpoint for all32 captured real feature/noise cases, resetting runtime state per case. It currently takes the artifact from capture provenance; an explicit optional artifact override would permit honest comparison without rewriting original captures. Existing production head batch can consume replayed hidden states and compare conditional proposals against recorded previous token IDs and exact target verification labels. Forward timing must be measured separately from loading and head timing. Approximate proposer changes preserve final strict-target greedy verification, but changed acceptance and end-to-end TPS remain unmeasured.
