# First completed owner-idle quality baseline

2026-10-20, native32b188f. The live owner monitor completed all16 full-vocabulary positions (four seeds and twelve KV-reusing q1 continuations), persisted its source-bound result and opened the adaptive compact-publication gate. The observer reports PASS_DURABLE_IDLE_BASELINE. A queued foreground request completed while the initial idle job was observed, after which the baseline finished. This is not a full client-KV integrity or learned-update rollback qualification.

The same512MiB tracked quota now suffices after attention/FFN metadata sizing, quality host/device LRU, seed scratch release, and private decode-graph retirement between cases. Peak tracked321,254,400B (306.37MiB). Backend pool/executable scratch is explicitly not included in this tracked peak. The16GiB available-memory guard observed minimum27.554GiB and sent no signals; it finished at the test boundary while the owned server remained running under a new bounded adaptation-workload guard.

| Path | Agreement | Mean KL (nats) | Mean TV |
| --- | ---: | ---: | ---: |
| All16 positions |11/16|0.995298|0.270535|
| Four prefill seeds |3/4|0.770809|0.270540|
| Twelve true q1 continuations |8/12|1.070128|0.270533|

These reproduce the independent incremental baseline. The reference preserves released FP4/FP8/BF16 weights without our additional IQ2/Q2 expert quantization; differences also include dense/KV arithmetic. No100% token agreement requirement is imposed. This small screen does not quantify broad answer accuracy.

## Generated-answer smoke screen

The12-task practical screen completed with10passed,2failed,0unscored. Checks parse JSON values and task constraints, accepting equivalent numeric spellings/key order; they do not compare generated token streams.

- decimal_invoice: native answered total29.0; independent arithmetic requires46.0.
- truth_table: native answered satisfiable=true; exhaustive three-color evaluation requiresfalse.
- The other arithmetic/extraction/transformation/reasoning/fact cases passed.

Before/after metrics show no pending, confirmed or rolled-back learned updates during this screen. Official FP4 hot overlays may still adapt; this is not a static hot-roster comparison. Exact requests, raw answers, usage and timing are retained in records/practical-quality-32b188f.json and its partial journal, with declared runtime identity and initial/final metrics. The official reference subsequently completed these12tasks: both passed10/12 and agreed on11/12 structured answers. See OFFICIAL_NATIVE_PRACTICAL_COMPARISON.md for the paired evidence and limitations.

The queued Paris request used17prompt/8outputtokens, prefill1099.8ms and decode548.9ms: strict7-forward decode12.75TPS at short context, not a64K result. Integrated64K500/10 remains unqualified.

The running40-request adaptation campaign must still demonstrate a real persisted learned update, whole-sequence paired assessment, and exact-ID confirmation or rollback. This completed baseline does not establish those steps or full-goal completion.

Subsequent token-rank analysis found one original fixed-length position occurs after reference EOS. The historical16-position numbers above are retained; the serving-like subset has15positions and11matches. See NATIVE_REFERENCE_TOKEN_RANKS.md for ranks, probabilities and the explicit post-EOS caveat.
