2048-query candidate source preparation only

The shared eligibility/layout helper now admits exactly1024/2048, retaining all dtype, sinks, alias, masks, sparse640-key and device gates. Strides/raw-history predicates derive from the explicitly admitted token count. Execution and central pool sizing already consume this SAME helper; no manual budget credit or kernel rewrite.

2048 workspace:503,840,768B (480.5MiB), cold page charge529,035,264B before independent ancillary requests. Scores0..320MiB; Q320..448MiB; probabilities alias320..480MiB after QK; denominator480..480.5MiB. The prior1024 pool receipt cannot qualify this. Fresh full producer/family metadata, physical admission, actual operator and stager tests are required before production merge.

Source-only prepared commands (do not execute while another job owns the GPU window):

```
python3 bench/run_check_prefill_two_pass_operator.py --run --tokens 2048 --build /home/llm-server/ds41-adaptive-runtime/build/server --output ~/.cache/ds41-runs/prefill-two-pass-2048
# Second mode reuses the same backend; only recompiles the small fixture.
python3 bench/run_check_prefill_two_pass_operator.py --run --reuse-backend --tokens 2048 --inverse-only --build /home/llm-server/ds41-adaptive-runtime/build/server --output ~/.cache/ds41-runs/prefill-two-pass-2048-inverse
```

Use `--tokens 2048` (space) in actual shell commands. The inverse-only command needs the first run's candidate/baseline backend directories copied or symlinked into its output before reuse. Each operator run requires exact actual dispatch, both Q layouts, rawprior0/128, full and partial selected rows, finite outputs, FP64 probes, changed-input owned capture and at least two replays. Inverse-only retains mandatory inverse RoPE; forward Q RoPE is disabled. No-RoPE/no-inverse is outside the existing production gate.

The earlier extracted kernel screen2048 measured29.355ms versus43.112ms fused (1.469×); actual1024 operator gain was1.280×. Neither predicts serving speedup or guarantees this candidate's admission. No build/GPU execution has occurred for this source preparation.
