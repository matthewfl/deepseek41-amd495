# Model-free replay cache churn cost

The current two-entry cache can impose a meaningful capture penalty when
confidence width adds graph owners. This screen establishes a few-millisecond
hypothesis for the observed aggregate churn, not a model throughput prediction
or a hard upper bound. It does not change production cache capacity or kernels.

Four independent graphs each contain7000 named SCALE nodes over256 F32 values,
using the maintained large-signature fixture geometry. Current root native
libraries, the actual mandatory provider (256MiB bank,128MiB opaque subdivision)
and8MiB arena are used. No model weights are loaded. Eager oracles cover eight
different inputs. Every measured invocation checks bitexact output and actual
capture/warm/replay counters; no fallback is allowed. One isolated TU was built
under the shared flock, then the GPU process completed with exit0 within60s.

| Actual mode | Samples | Median scope ms | Host submit ms | Full sync wall ms | Stream event span ms |
|---|---:|---:|---:|---:|---:|
| Eager |8|0.000020|7.018|13.964|13.955|
| New entry warm |8|0.000860|8.526|17.070|17.045|
| Capture and first launch |8|0.000355|31.980|47.001|46.990|
| Actual replay |8|0.001305|1.463|14.838|14.827|
| Four-way alternation |16|0.000355|8.615|17.175|17.167|

Four-way alternation produced16 warmups,14 evictions, zero captures/replays.
Two consecutive calls per graph produced8 warmups+8 captures,6 evictions,
zero replays. This reproduces geometry-driven churn with actual counters.
Warm/capture/replay timings are eight cycles with explicit invalidation between
cycles, so their states are directly classified rather than inferred from flags.

Applying the parent's observed aggregate delta of27 extra warmups and12 extra
captures, relative to replacing those calls with replay, gives:

- Warm component: `27*(17.070332-14.8377155)=60.281ms`.
- Capture component: `12*(47.000963-14.8377155)=385.959ms`.
- Combined synthetic cost:446.240ms over the entire counted interval.

If that interval had89 measured rounds, division would give5.014ms/round;89 is
only an illustrative denominator, not established by this screen. Actual
counter intervals include untimed work and must be joined to real request
boundaries before estimating timed savings. This is neither an upper bound nor
a promise: the graph has7000 SCALE launches, different dependencies and less
GPU arithmetic than the target. HIP event spans include host starvation and
the capture interval; they are not pure kernel execution sums. Eager is slightly
faster than replay for this graph, so do not assume replay is always beneficial.
Capture adds CPU recording/instantiation before the first launch, explaining why
its penalty is materially larger than warm-versus-replay in this diagnostic.

Reproduce from the source worktree, with existing root native libraries:

```sh
flock ~/.cache/ds41-gpu.lock python3 tools/diagnostics/screen_eager_replay_cost.py
```

Raw per-call timings/counter deltas and median summaries are committed under
[evidence/replay-churn-cost](evidence/replay-churn-cost/summary.json). No second
GPU run or cache-size experiment was performed. A larger cache should first
prove admitted metadata/opaque lifetime bounds, then compare actual serving
capture counts and timed rates; evictions alone are insufficient evidence.
