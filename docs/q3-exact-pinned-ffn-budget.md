# Current exact q3 FFN budget

The completed kernel-only SDK profile is `/home/llm-server/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-profile-v1`. It passed functionality with GDB exit0,85 actual replays and zero process swap. It is a profiled diagnostic, not an unprofiled headline qualification. The current strict native MTP, router fusion, arena and replay configuration remains the measured subject.

The maintained analyzer joins exact terminal `ds4-spec-summary` CLOCK_MONOTONIC intervals to their enclosing HTTP cases and clips crossing kernels. The prior SDK bracketing probe at decode17-baseline-profile/sdk-clock.json verifies that clock domain; it is not fresh per-run calibration. Cold has62 rounds, continued28. [FFN name budget](evidence/q3-exact-pinned-ffn-budget.json), [maintained kernel report](evidence/q3-exact-pinned-kernel-budget.json), and [source/input provenance](evidence/q3-exact-pinned-budget-provenance.json) are preserved.

Reproduce from the repository with:

```sh
python3 tools/analyze_kernel_profile.py /home/llm-server/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-profile-v1 --clock monotonic_ns --clock-probe /home/llm-server/.cache/ds41-runs/decode17-baseline-profile/sdk-clock.json --top 50 --output /tmp/kernel-analysis.json
python3 tools/diagnostics/analyze_ffn_kernel_budget.py /home/llm-server/.cache/ds41-runs/decode17-q3-exact-replay-router-pinned-profile-v1 --clock-probe /home/llm-server/.cache/ds41-runs/decode17-baseline-profile/sdk-clock.json --output /tmp/ffn-analysis.json
```

## Actual per-round kernel budgets

Durations are summed kernel milliseconds; family/source names identify implementations, not independently proven target/draft ownership. In this trace total kernel sum equals total union, but that does not establish an instruction-level critical path or removable overhead.

| Family | Cold ms/round | Continued ms/round | Calls/round |
|---|---:|---:|---:|
| Compact IQ2 gate/up |21.6039|21.4935|40|
| Compact Q2 down |18.3948|18.3701|40|
| Native FP4 gate/up |2.2606|2.2392|40|
| Native FP4 down |2.3487|2.3294|40|
| Native input prepare |.5667|.5791|40|
| Native hidden quantize |.2005|.1948|40|
| Native output copy |.1770|.1678|40|
| Compact Q8 activation |.4475|.4477|80|
| FFN initialize/expand/combine |1.0857|1.0840|120|
| Named FFN total |47.0854|46.9057|—|
| All kernel union/sum |138.3094|137.8666|5597.3 /5554.8 total|
| Native session wall |182.9189|183.8586|—|

The FFN table excludes generic journals: `ds41_capture_paged_rows` adds1.7519/1.7396ms per cold/continued round. Other generic pointwise work cannot safely be attributed by source names alone. GPU-uncovered session wall is44.6095/45.9920ms per round; this includes initialization/retirement and dependency gaps, and is **not** a claim of removable CPU time.

Compact projections total39.9987/39.8636ms: approximately85% of named FFN, and28.9% of all GPU kernel time. Native projections total4.6093/4.5686ms: approximately9.8% of named FFN and3.3% of all GPU kernel time. Adding native prepare/quant/copy gives5.5535/5.5103ms. Native call counts do not reveal selected native route fraction: all routes launch these kernels even when formats skip work. This run's final owner snapshot has71 hot versions/1,353,646,080 hot bytes,76 publications and0 load failures, but cache inventory also does not establish route hit rate.

## Consequence for further work

Cold/continued FFN budgets agree within0.4%, with the same40-layer projection counts and existing implementation families. This does not uncover a new native-dominated regime. The prior q4 native6.57ms observation is width/workload-confounded and should not motivate another native-only rewrite. Compact per-layer projection time is approximately1.000ms, consistent with the existing shape-matched model-free pipeline screen rather than an unexplained production-only slowdown.

The large untested-kernel claim is therefore unsupported: actual route reuse has a limited payload ceiling, identical-payload load tests leave modest headroom, NonCoherent/device allocation origins show no large difference, and measured integer WMMA/Gufo row-group/native-dot variants regress. Activation/fusion traffic is tiny compared with weight traffic. No new FFN kernel parameter loop is justified by this profile.

The larger independent kernel family is `mul_mat_vec_mxfp8<3,4>` at38.741/37.516ms per cold/continued round; it is outside this FFN compact/native family audit and is already assigned to the dense-kernel owner. Any next FFN experiment should identify a concrete supported layout or materially different real route distribution first, rather than treating the whole47ms as freely removable.
