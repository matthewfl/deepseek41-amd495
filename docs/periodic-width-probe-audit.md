# Width-cost persistence and periodic exploration audit

Latency-cost persistence is already implemented. `DeepSeek4DSparkSerialSession::Impl` in `deepseek4_dspark_spec.cpp` loads/stores the mutex-protected process-wide `SpecWidthCostMemory`. `adaptive_spec_width.h` buckets context lengths and preserves genuine live-sample counts; an imported measured width starts beyond its four-sample hold. Successful observations alone are stored by `dspark_request_progress.h`. Acceptance/confidence remains request-local. Retaining costs is therefore not a new optimization.

The previous B2 four-sequence suite had timed round counts128/24/107/136/135, hence at most28 periodic upward probes (one every17 steps). Its q3−q2 prices were ~22–24ms. Eliminating every unsuccessful extra-width probe would optimistically save ~.62–.67s; this is not an achievable-gain estimate because some steps already choose q3 and successful probes yield extra tokens. Normal summaries lack per-round decision reasons.

One CPU-only ablation disabled only periodic upward probing in a temporary header, preserving all other confidence/calibration/exploration behavior. The existing51 cold/25 continued fixed-B2/q3 captured nonterminal states supply observed accepted-prefix lengths; no unobserved branch is assigned a label. Both policies receive only their offered prefix. The original q3 states remain teacher-forced: changing width can change subsequent rollout states, which this screen does not predict.

Mechanical costs were fixed at106.194336/130.578552ms (cold q2/q3) and110.806870/132.753677ms (continued), taken from suite summaries, not inferred unmeasured per-state latency. The existing runner uses estimate seeds rather than reproducing live shape-seed/admission evolution. No new thresholds were searched.

* Full cold: current123 outputs/6318.127128ms vs ablated122/6269.358696ms, conditional rate19.467794→19.459726 (slightly worse).
* Chronological heldout final26 cold states:56 outputs for both;3199.968624→3175.584408ms, conditional gain0.768% from one avoided unsuccessful probe.
* Continued fresh controller:61 outputs/3231.054697ms for both; decisions unchanged.
* Cold step17 loses one genuinely accepted extra output when the periodic probe is removed; step34 saves a wider verification with no output loss.

These old captured cohorts do not establish a current four-sequence gain or serving TPS. **Reject a policy change**: the full cold result is flat/slightly negative and continued provides no benefit. No production header, GPU work or model load was changed. Raw results and a single-ablation reproduction script are in `docs/evidence/periodic-width-probe/`; run `python3 docs/evidence/periodic-width-probe/reproduce.py` with the referenced small capture JSON files available.
