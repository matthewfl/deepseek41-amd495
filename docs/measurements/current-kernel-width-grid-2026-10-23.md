# Current-kernel width comparison

One model load tested the current split5 attention, direct exact indexer,
1024-candidate greedy draft shortlist, admitted arena and corrected reference
MTP arithmetic. Each case restored the same 65,536-token prefix, processed the
same suffix, and generated 512 tokens. This is a frozen offline diagnostic,
not normal adaptive HTTP qualification.

| Width policy (paged HEAD1) | Sustained TPS | Outputs / round | Accepted / proposed |
| --- | ---: | ---: | ---: |
| Fixed2 | 13.718 | 1.6754 | 206 / 304 |
| Fixed3 | 13.996 | 2.0857 | 266 / 489 |
| Fixed4 | 12.680 | 2.3122 | 290 / 660 |
| Fixed5 | 10.638 | 2.3767 | 296 / 856 |
| Adaptive, cap5, confidence off | 14.073 | 1.8514 | 235 / 402 |

**All five HEAD1 cases produced exactly the same 512 token IDs.** Adaptive
width is only about 0.55% faster than fixed3 in this one comparison, so further
width tuning is not a demonstrated route to17TPS. Wider fixed batches gain
accepted outputs per round but cost too much. No quality/speed tradeoff was
introduced through relaxed acceptance: every case uses strict greedy ratio1.

The original full-grid validity gate correctly failed (process exit1, no
crash). Its legacy first reference used HEAD2/exact-size maps and produced a
different token at output index66, then a different history. It measured11.437TPS,
but that number is not a matched-output speed comparison with HEAD1. The raw
report remains unchanged and invalid; identifying the internally matching HEAD1
cohort does not turn the whole run into a passing qualification.

Actual owner publication counters were unavailable from this standalone
executor's asynchronous telemetry snapshot. Autopromotion was configured off,
but the report preserves `publications_unchanged=null`, not an inventedzero.
Consequently even the matching cohort remains a diagnostic with incomplete
publication verification. Normal HTTP testing with adaptive ownership must
verify any chosen change independently. There was one ordering/repeat, no
confidence interval, and no broad quality evaluation.

[Compact evidence and raw-file hashes](current-kernel-width-grid-2026-10-23.json)
retain all measured rates, settings, token hashes, and limitations. The harness
now permits a HEAD1 mode as the first reference for future matched-policy grids;
the default legacy list stays intact. The next software experiment targets
backend graph replay and dispatch overhead, rather than more width sweeps.
