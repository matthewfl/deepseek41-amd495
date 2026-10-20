# Actual incremental native sequence baseline

2026-10-20. Source52f0d2a, before learned expert adaptation. This completes the previously missing actual-q1 baseline; it does not qualify the complete adaptive design.

The probe held suite.lock and ran under GDB. Four exact teacher prefixes seeded private requests; each then consumed three teacher-forced tokens through normal decode and reused its KV cache. The16 full-vocabulary outputs match the exact recorded teacher prefixes. Candidate execution evidence is independently checked by the comparison tool, including row IDs, token counts, path and cached-prefix counts.

| Path | Positions | Top1 agreement | Mean KL (nats) | Total variation |
| --- | ---: | ---: | ---: | ---: |
| All | 16 | 0.6875 | 0.995298 | 0.270535 |
| Prefill seeds | 4 | 0.7500 | 0.770809 | 0.270540 |
| Actual q1 decode | 12 | 0.6667 | 1.070128 | 0.270533 |

The reference is the released official FP4/FP8/BF16 checkpoint evaluated by the existing Python reference implementation, without additional expert quantization. It is not an unavailable all-BF16 checkpoint or an independent oracle. Candidate experts use the IQ2/Q2 baseline with native-hot policy enabled. This screen does not isolate quantization from dense/attention/KV arithmetic or policy differences. It is a small fixed sentinel, not broad task acceptance. Agreement alone does not establish answer quality.

Teacher-greedy continuation NLL is0.543134 for the reference and2.336639 for the candidate. These are short teacher-selected continuations, not corpus perplexity. Compared with the older full-prefix-prefill screen, actual decode has larger KL; do not treat the old screen as decode validation.

The typed diagnostic plan admits only context<=256, with8GiB inference workspace instead of the unchanged normal16GiB64K plan. Startup required176.058GiB against183.545GiB available. The independent16GiB guard observed minimum28.685GiB, sent no signals, and the child exited0 normally. Process VmSwap was sampled0 during loading. This is not a64K throughput or peak-allocation qualification. CPU source builds overlapped part of loading, so timings here are not a controlled benchmark.

The first launch failed before execution because a colon-separated library path was supplied where the launcher requires one directory; the successful retry supplied the HIP directory and the remaining directory via LD_LIBRARY_PATH. During the run, CMake relinked unchanged GGML source libraries; the process retained its original deleted-inode mappings. Subsequent probe builds now snapshot all four matching libraries and verify linkage to those immutable copies. The successful probe's source/archive/binary manifest is local under adaptive/quality/build-incremental-diagnostic-52f0d2a in the native repository.

Evidence: records/native-incremental-diagnostic-52f0d2a-quality.json, complete retry.log, guard.json and compare.log. Binary logits remain under cache/quality/native-incremental-diagnostic-52f0d2a. The comparison tests now check separate path aggregates and reject missing or mismatched incremental evidence (five tests passed).

Next: run the owner-idle monitor with explicitly admitted measured workspace, validate before/after expert updates and rollback on real logits, then requalify the complete runtime at64K. The new owner adapter is integrated but not yet GPU-qualified. Its previous64MiB allowance cannot cover the legacy160MiB seed graph metadata arena; allocation-site bounds and a larger explicitly admitted test quota are in progress.

Subsequent token-rank analysis found one original fixed-length position occurs after reference EOS. The historical16-position numbers above are retained; the serving-like subset has15positions and11matches. See NATIVE_REFERENCE_TOKEN_RANKS.md for ranks, probabilities and the explicit post-EOS caveat.
