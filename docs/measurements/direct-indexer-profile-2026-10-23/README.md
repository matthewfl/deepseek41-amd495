# Fresh normal q3 profile, 2026-10-23

Authoritative run: `~/.cache/ds41-runs/decode17-normal-direct-q3-profile`.
Server closed with exit0; ready→final direct-indexer launches0→2424.
Normal adaptive publication remained enabled. The trace contains65 cold rounds.
Diagnostic profiling timings are not headline TPS.

| GPU summed ms/round | Fresh | Earlier baseline |
|---|---:|---:|
| Dense MUL_MAT |53.535|53.473|
| Adaptive FFN |47.644|52.648|
| Attention |26.321|29.656|
| Indexer |1.880|14.561|

Fresh indexer is7.74x faster. Dominant kernels: MXFP8 q3 four rows37.362ms,
WMMA attention headgroup1 23.791ms, compact gate/up20.929ms, expert down17.298ms,
BF16 draft head5.541ms. MXFP8 loads/decodes weights outside its column loop;
q3 shares each weight across all three columns. Major logical dense payload
9.624GB/round implies37.59ms at256GB/s or42.58ms at measured226GB/s before
activation traffic/arithmetic. No credible additional20ms dense saving identified.

The cold decode envelope is203.841ms/round; GPU union155.751ms, uncovered48.089ms.
These are occupancy intervals, not critical-path attribution. Baseline changes
include headgroups, FFN dispatch, active publications and60→65 rounds; differences
are not single-change controlled TPS evidence.

## Reproduction

Run this under the exclusive ds41-gpu.lock after coordinating GPU ownership:

```sh
python3 tools/qualify_speculation.py --mode exact --spec-width 3 --adaptive-width 0 --confidence-width 0 --map-buckets 1 --paged-attention-head-groups 1 --direct-paged-indexer 1 --reference-linear 1 --input-rms 0 --minimum-probability-ratio 1 --decode-target 17 --prefill-target 500 --port 8147 --profile-sdk SDK_ROOT --output RUN_DIRECTORY
```

SDK_ROOT was `/home/llm-server/.local/share/containers/storage/overlay/33371499aa9287ff294304d2c2402a25658acbee360f16e2df44ce41fcd06860/diff/usr/local/lib/python3.12/site-packages/_rocm_sdk_core`.
Generate analyzer sidecars from the terminal manifest, then analyze:

```python
import json, pathlib
p=pathlib.Path('RUN_DIRECTORY')
x=json.loads((p/'results.json').read_text())
assert x['gdb_exit']==0 and x['finished_utc']
(p/'profile/progress.json').write_text(json.dumps({'cases':x['cases']}))
for c,r in zip(x['cases'],x['requests']):
    (p/'profile'/(c['name']+'.json')).write_text(json.dumps(r))
```

```sh
python3 tools/analyze_profile.py RUN_DIRECTORY/profile --clock monotonic_ns --top 50 --output RUN_DIRECTORY/analysis.json
```

Earlier same-SDK timestamp bracketing (`decode17-baseline-profile/sdk-clock.json`)
verified CLOCK_MONOTONIC rather than MONOTONIC_RAW. Fresh analysis explicitly
selects that clock, not an independent fresh clock probe. CSV containment alone
cannot distinguish both clocks. Request sidecars use recorded case order.

## Uncovered intervals and graph feasibility

`gap_attribution.py` intersects kernel-union complements with CPU APIs/markers.
Fresh uncovered intersections per round: paged verifier41.791ms, Engram worker
read9.207ms, Engram consumer wait6.163ms, dispatch7.788ms; API intersections:
stream synchronize15.687ms, memcpy5.433ms, launch3.374ms. These sets overlap and
must never be added. Large uncovered gaps include82/55/49ms individual outliers.
No defensible >=10ms/round removable scheduling gain has yet been established.

Whole-verifier replay remains blocked both by build HIP_GRAPHS=OFF and backend
`!expert_demand` eligibility. The provider acquires leases per expert op and may
synchronize on lease destruction; replay skips those CPU acquisition points.
Stable graph tensor addresses alone do not prove expert physical residency.
A safe path must acquire the entire round's necessary pages before replay,
retain leases through stream completion, honor pressure/demand/cancellation,
and preserve descriptor publication, sample journals and Engram input refresh.
Routes depend on intermediate tensors, so acquiring all required pages before
whole replay is not directly available. Capturing spans between expert boundaries
avoids this issue but must retain bounded pool scratch and exclude host-read
Engram/broadcast boundaries. The trace does not yet prove a10ms budget for such
spans; previous FFN-only replay ceiling1.37ms remains insufficient. No replay gate
was removed and no implementation is proposed without a measured span budget.
