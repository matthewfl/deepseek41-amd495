# Larger shared compact FFN batch

Synthetic actual-operator test: four independent 2,048-row inputs versus one
packed 8,192-row bulk FFN, including packing and output scatter. Model geometry
is D5120/H2304/E384/six routes; all experts use compact IQ2/IQ2/Q2. It does not
model the active native FP4 experts observed in serving, or attention, dense
projections, journals and coordinator allocation. No serving TPS is claimed.

| Routing pattern | Four separate operations, ms | Packed operation, ms | Speedup |
|---|---:|---:|---:|
| Uniform |434.992|222.204|1.958x|
| Common hot/skew |481.611|275.508|1.748x|
| Disjoint expert sets |226.662|235.058|0.964x|

Full split/packed outputs and replay are bitwise equal for all three cases.
The 8,192-row uniform result has about twice the rows-per-second of the earlier
2,048-row packed result. Absolute values come from separate runs, so this is a
batch-width screening observation, not a controlled improvement measurement.
Even this uniform rate leaves little whole-engine budget at 1,600 TPS: charging
20 equivalent full FFN layers alone gives about 1,843 TPS before other work.

Reproduce under the shared resource lease:

```
python3 bench/run_prefill_ffn_four_chunks.py \
  --lib-dir build/server/runtime/deps/llama.cpp/ggml/src \
  --member-rows 2048 --output-dir /tmp/ffn-four2048 --run
```

`results.log` records allocations, route occupancy, complete timings and output
checks. This wider cohort is not admitted or implemented in the serving path;
the initial coordinator family remains four 512-row members.
