Actual stager diagnostic, 2026-11-04

One private fixture TU based on e69c008, fresh paired main common archive, frozen PAD8 and two-pass backend libraries from the operator qualification. Count2,1024 rows/member, ratio2, top512 indexer, two full bands plus six-row tail; synthetic immutable MXFP8 shared weights. No model-quality, serving-throughput, or production-memory claim.

Test-only observer retains the existing attention-context diagnostic output and reads it after graph completion, before output-A/HC/FFN. Five full 33,554,432-element contexts compare finite with NMSE8.15–8.18e-10 and maxabs0.000152. Specific two-pass launch counts are1/3/5/6/9 versus baseline0. Both complete route/native-count/per-request-journal assertions, cancellation and ownership checks. Compression counters and Engram histories match bitwise across backends.

Whole-stager numerical qualification DOES NOT PASS: both terminate with the same14 pre-existing serial-versus-packed numerical-budget failures. Across backends, propagated later-layer states/features have maximum NMSE0.000716 and maxabs1; first-layer raw/cache states are exact. This fixture establishes actual attention dispatch and local arithmetic, not downstream quality equivalence. All original gates remain intact.

The initial failed run inherited production causal-tail flags on a deliberately non-cone two-layer fixture and failed cohortserialbegin. Removing those two inapplicable fixture environment flags allowed the actual runs; failed log retained. No runtime admission/provider changes were made.

Reproduce compile plus paired GDB runs under exclusive lock:

```
flock -n ~/.cache/ds41-gpu.lock python3 bench/qualify_stager_two_pass.py --main /home/llm-server/ds41-adaptive-runtime --output ~/.cache/ds41-runs/prefill-two-pass-stager --backends ~/.cache/ds41-runs/prefill-two-pass-integration
OPENBLAS_NUM_THREADS=1 python3 bench/compare_stager_attention.py ~/.cache/ds41-runs/prefill-two-pass-stager
OPENBLAS_NUM_THREADS=1 python3 bench/compare_stager_states.py ~/.cache/ds41-runs/prefill-two-pass-stager
```

The driver intentionally accepts only normal completion or the known final numerical failure AFTER authority checks; no other failures are accepted. Binary dumps remain in the local artifact directory, not the repository. Observer output extends diagnostic lifetimes, so its allocations are not production admission evidence.
