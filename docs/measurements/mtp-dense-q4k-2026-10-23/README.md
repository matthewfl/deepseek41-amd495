# Diagnostic MTP dense Q4_K experiment

Do not promote this variant: a bounded offline screen found a small draft-core saving accompanied by slightly worse observed target-prefix agreement. The target, strict-greedy verifier, native MTP experts, and shared BF16 vocabulary head were unchanged. This is proposer-only approximation, not a new target precision path.

`ds41-requant-draft` streams current native MTP dense MXFP8 tensors through existing GGML dequantization and Q4_K quantization APIs, with64-row bounded chunks and at most32 CPU workers. It copies metadata values and untouched payloads exactly, refuses overwrite/no-MXFP8/non-dense-MXFP8 input, rejects nonfinite source/results, and only publishes the output after successful completion. No external weight download or new engine format is involved.

Conversion took8.974s;25 dense tensors changed, saving264,683,520 bytes (~252.4MiB). All54 untouched tensors have identical SHA256s in `untouched-validation.json`; all metadata fields compare equal. The tiny maintained CPU fixture independently decodes native input, validates numerical error, round-trips metadata/offsets, checks untouched MXFP4/BF16 byte equality, and exercises overwrite/already-converted refusal. The actual production-sized conversion reports per-tensor decoded error in `conversion.jsonl` (weight NMSE approximately.005–.006); these are diagnostic measurements, not quality tolerances.

`ds41-replay-draft` accepts optional `--draft ALTERNATE.gguf`; original capture provenance remains unchanged, while replay metadata records the effective artifact and timing. Each case starts from reset runtime state and evaluates identical input twice, asserting identical hidden/confidence outputs. The second measurement excludes graph construction but still uploads the full128-token feature context, unlike serving's incremental-context reuse.

Both variants replayed32 actual recorded feature/noise states, retaining one loaded MTP per batch. The native replay reproduces all32 captured hidden arrays byte-exactly. The existing production bias-aware head benchmark evaluates the64 observed proposal positions against recorded previous token IDs and unchanged exact target labels.

| Measurement | Native MTP | Dense Q4_K |
|---|---:|---:|
| First forward median |23.994ms |20.736ms |
| Warm forward median |14.597ms |11.006ms |
| Recorded native proposals reproduced |64/64 |62/64 |
|1K shortlist versus own full BF16 head |64/64 |64/64 |
| Accepted proposal-prefix sum on32 recorded states |60 |58 |
| Both proposals accepted |29/32 |28/32 |

The two changed proposals are case000/depth0 (4114→23249) and case005/depth1 (4701→5453). Head shortlist agrees with full head for both, so these differences arise from the changed core. Recorded-state yield proxies `(32+60)`→`(32+58)` lose2.17%; a3.59ms saving against a~157ms round is only2.29%. These are not an online TPS projection, and the timings are a single native-then-Q4_K order without ABBA. This limited cohort does not justify an expensive full-model qualification or expert requantization.

## Reproduction

Targets require the existing benchmark-enabled build. Hold the shared GPU lock for compilation, conversion and GPU replay/head work; use new output paths. The canonical prepared artifact is never replaced.

```sh
ds41-requant-draft NATIVE_MTP.gguf NEW_DENSE_Q4K.gguf 32
ds41-replay-draft CAPTURE_MANIFEST.json NEW_NATIVE_REPLAY_DIR
ds41-replay-draft CAPTURE_MANIFEST.json NEW_Q4K_REPLAY_DIR --draft NEW_DENSE_Q4K.gguf
```

Use the same `LUCE_DS41_MTP_HOST_MAPPED=1`, `LUCE_DS4_DRAFT_SWAP=0`, `LUCE_DS41_DSPARK_REFERENCE_LINEAR=1`, `LUCE_DS41_DSPARK_REFERENCE_QAT=0`, and `LUCE_DS41_DSPARK_INPUT_RMS=0` for both. For head comparison, make a derived manifest whose `capture` points to each replay output directory, retain the original path separately, and provide a symlink to the original `noise_ids.i32`; do not edit original captures. Then run existing `ds41-bench-draft-vocab HEAD.bf16 MTP.gguf --batch DERIVED_MANIFEST.json`.

Raw head rows, summary, source digests, and GGUF **header-only** digests accompany this report. Untouched payload digests cover all54 copied tensors. Whole-artifact hashes were not reread merely to duplicate those checks before the next full-model profile.
