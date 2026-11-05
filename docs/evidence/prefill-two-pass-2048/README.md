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


Completed qualification receipt

- Private one-fattn-TU build from source90ed624/6dd5169; fresh immutable main objects. Both forward+inverse and inverse-only modes pass both head-major/token-major layouts, rawprior0/128, partial selections and changed-input owned capture. Each mode:4captures/8replays/0fallbacks; full output replay/layout comparisons exact. Forward+inverse FP64 probes NMSE2.61–2.72e-8, maxabs4.75e-6. Specific launch counter proves actual dispatch.
- Actual token-major operator ABBA, HG2/W16/PAD8 production environment, seven postwarm HIP events per run: baseline44.111/43.256ms; candidate32.384/32.134ms. Mean-median ratio1.3541x. Includes selection/visibility/RoPE preprocessing and all four passes; each run capture1/replay9/fallback0. Full67,108,864-float baseline/candidate NMSE6.46e-8, maxabs7.67e-6. No serving-TPS claim.
- Actual central pool request503,840,768B, total charge541,216,768B; observed peak equals bound. Complete8211-graph uniform6..2048/member1..4 producer: kernel466,829,312→541,216,768B, full execution floor13,273,022,464→13,347,409,920B (+74,387,456B). Full401408capacity/4slots,131072staginghistory, fallback, sharedHC, platform/replay charges retained. This is metadata admission proof, not successful physical server admission.
- Actual count2×2048 stager: five full67,108,864-element attention contexts finite, local NMSE about5.15e-10/maxabs about0.00016; specific launch counter positive only candidate. Committed route/native-count/perrequest-journal assertions, cancellation/owner checks complete. Compression counters and Engram history exact across backends. Later nonlinear state/feature payloads differ (maximum NMSE0.001457/maxabs1).
- WHOLE-STAGER QUALITY REMAINS FAILED: both baselines retain the same14 serial-versus-packed numerical-budget failures and final nonzero exit. No existing threshold/gate changed. Local attention qualification is not downstream quality/argmax or serving qualification. Diagnostic preserved context roots extend lifetimes; fixture allocations are not production memory proof.

Actual jobs73165(operator),79728(paired metadata),56376(actual timing),54503(stager),28890(inverse-only) all terminal; no model loaded. Frozen backend libraries and large binary dumps remain in local artifact directories. `timing-reproduce.py` and `metadata-reproduce.py` record exact local recipes; invoke under the shared nonblocking flock. Stager reproduction uses `bench/qualify_stager_two_pass.py --rows 2048` (space between flag and value), with --main/--output/--backends as in prior qualification. Production merge requires fresh paired rebuild and physical admission; no successful full-stager-quality claim follows from this receipt.
