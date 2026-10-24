# Actual adaptive controller, captured B2 q3 states

The pure CPU runner includes the production `adaptive_spec_width.h` unchanged (max3/min2, default acceptance model, actual exploration/calibration logic). It selects using preverify confidence, then reveals only the hypothetical offered prefix to `observe()` and `observe_confidence()`. Width costs are explicitly fixed mechanical scenarios; every cost observation equals that width's scenario cost. This does not infer unseen q2 runtimes from q3 traces.

Inputs: `~/.cache/ds41-runs/decode17-q3-seed-block2-confidence-capture-v1/{cold,continued}-confidence-conservative.json`, generated with complete head-only replay. There are51 cold and25 continued nonterminal states. The first25 cold states warm the controller; the final26 are chronological heldout. Continued is separately scored with a fresh request controller. An additional explicitly hypothetical full-cold calibration carry is reported; production resets request confidence, so that carry is not current behavior.

| Scenario q2/q3 ms | Cold heldout q2/q3 | Conditional gain | Fresh continued q2/q3 | Conditional gain |
|---|---|---|---|---|
|122.128/149.024 (old measured width-grid ratio)|8/18|+2.23%|4/21|+2.97%|
|120/144 (conservative supplied scenario)|7/19|−0.72%|4/21|+2.74%|

Carrying cold calibration gives the same continued decisions as the fresh controller here. These are teacher-forced one-step costs/yields, **not** an actual mixed-width trajectory or TPS forecast. The small cold result changes sign under reasonable cost ratios; this cohort does not strongly justify a new production policy or promise17TPS. New q2 cost data would resolve the most material uncertainty. Runtime B2 adaptive/confidence guards remain unchanged.

Reproduce (tiny CPU compile only):

```sh
g++ -std=c++17 -O0 -I runtime/src bench/confidence_controller_replay.cpp -o /tmp/confidence-controller
python bench/confidence_controller_replay.py --binary /tmp/confidence-controller \
 --cold /path/to/cold-confidence-conservative.json \
 --continued /path/to/continued-confidence-conservative.json \
 --cost-ms 122.128 149.024 --output /tmp/controller.json
CONFIDENCE_CONTROLLER_REPLAY=/tmp/confidence-controller python tests/test_confidence_controller_replay.py
```

Two tests prove unoffered second-depth labels cannot affect feedback/next decisions, future labels cannot affect the current selection, and explicit request reset exactly reproduces a fresh replay. No GPU or production changes. The tiny header runner compiled in0.23s while the normal qualification owned the GPU; no substantial build or GPU contention occurred.
