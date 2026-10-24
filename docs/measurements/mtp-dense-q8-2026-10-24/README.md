# Diagnostic dense Q8_0 proposer artifact

**Comparison limitation discovered afterward:** the converted integer storage
also bypassed the native FP8 input-QAT predicate in `dspark_linear_input`.
Reference-linear mode still performs BF16 boundaries and other reference QAT,
but these converted dense inputs lacked their original FP8 stage. Thus this
screen compares two weight *and activation* paths; it does not rule out a
corrected Q4_K/Q8_0 recoding that preserves original input semantics. An explicit
per-tensor source-precision policy is being implemented before retesting. Raw
measurements below remain valid for the tested artifacts and code.


The converter now accepts an optional destination type, `q4_k` or `q8_0`, preserving Q4_K as the default. Only dense MXFP8 tensors change; existing metadata values and all other tensor payloads remain untouched. It uses standard GGML quantization, 64-row streaming chunks, at most 32 CPU workers and atomic final rename after successful conversion. No target precision or serving default changes.

```
ds41-requant-draft NATIVE_MTP.gguf NEW_DRAFT.gguf 32 q8_0
```

Actual artifact: `/home/llm-server/.cache/ds41-runs/verify17-mtp-dense-q8/model.gguf`. Conversion took 7.542 seconds and changed exactly 25 dense tensors. The output is 7,968,079,872 bytes, versus native 7,950,516,228: Q8_0 is slightly larger, not a memory-saving claim. Decoded per-tensor NMSE is 2.94175e-5 through 3.70061e-5. These are weight errors, not target task-quality thresholds or proposal acceptance predictions.

Independent validation compared all GGUF metadata fields and tensor names/shapes. The 54 untouched MXFP4/BF16/etc payload SHA256s match native exactly; the adjacent JSON records them. Original native/Q4_K artifacts were not changed. Conversion and validation held the campaign flock; no GPU or full target load was performed.

The maintained `ds41-requant-draft-test` now exercises both formats, independent MXFP8 decode plus standard destination dequantization, exact reported squared-error/energy agreement, untouched bytes, metadata, overwrite/already-converted refusal, invalid destination type and nonfinite-source failure cleanup. Both pass: synthetic NMSE Q4_K=0.0023635, Q8_0=0.0000543589. The nonfinite fixture uses an invalid scale that actually decodes to infinity, rather than assuming a reserved code is propagated as NaN by this decoder.

The existing alternate-draft block screen can compare native and Q8_0 B2 on the same captured states with the unchanged tied BF16 head. All uncensored cases must be retained, with unknown conditional second labels reported as bounds. This converter evidence does not establish a performance gain or justify a full-model qualification by itself.

## Hard captured B2 cohort

The model-free screen completed all 78 states with the same BF16 vocabulary
head, shortlist, features, noise, reference linear settings and effective B2.
No target model was loaded. Both native and Q8 runs exited 0. Excluding censored
terminal rounds gives:

| Phase / variant | States | First proposal correct | Prefix lower–upper | Mean core + head |
| --- | ---: | ---: | ---: | ---: |
| Cold native | 51 | 43 | 75–75 | 13.204 ms |
| Cold Q8_0 | 51 | 41 | 72–72 | 11.365 ms |
| Continued native | 25 | 20 | 36–36 | 13.209 ms |
| Continued Q8_0 | 25 | 21 | 37–38 | 11.283 ms |

The cold fixed-state yield proxy falls from 126 to 123, or 2.38%, while the
1.84 ms proposer saving is roughly 1.36% of the current 135 ms serving round.
This does not support a cold-throughput improvement, so no full-model Q8 trial
or serving promotion is justified yet. These are conditional teacher-forced
proxies, not rollout TPS. A changed correct first proposal can leave the next
target label unavailable; the continued upper bound explicitly retains that
uncertainty. All uncensored states are included regardless of proposal changes.

The fresh native control has the documented cold-042 second-proposal mismatch;
both native alternatives are wrong, so its prefix remains one. Runs were
Q4_K, native, then Q8_0 with three warm repetitions per state; they are not an
ABBA causal timing comparison. Raw paths and sums are in
`hard-cohort-summary.json`. Final serving quality would remain protected by
strict target verification; this screen measures useful proposal yield.

Context-cache limitation: this screen resets the draft runtime cache for each
case and projects all 128 captured context-feature rows. Normal serving enables
`LUCE_DS4_DRAFT_CONTEXT_KV_CACHE` and usually projects only newly committed rows.
The measured proposer differences above therefore cannot forecast steady-state
serving savings, and the percentages against a serving round are illustrative
comparisons, not predicted speedups. Enabling the cache while retaining per-case
resets would not resolve this difference. The cold-042 replay mismatch remains
unexplained; full-context versus incremental projection is a hypothesis, not a
confirmed cause.
