# Four-stream component profile after metadata reuse

Four fresh16K prompts completed in **188.714256s /347.276360 aggregateTPS**.
Native logs prove one four-member cohort,1024rows/member. All65536 tokens were
fresh; each request produced one token. The server retained401408 capacity,
four slots, balanced hardware mode and the existing numerical policy. MTP was
off. This is an instrumented short diagnostic, **not128K target qualification**.
Both controller and launcher exited0; final swap and expert demand waits were0.

The128K isolated reference is331.04TPS in the earlier configuration screen.
The earlier four-client16K result343.70TPS formed three-plus-one cohorts and
used another prompt tag/residency state; it cannot isolate metadata reuse or
profiler overhead. No full-model speedup is attributed to metadata reuse here.

## Where the time goes

The trace contains556786 kernels; their occupied interval union is170.625s.
This is interval coverage, not hardware utilization. GPU categories are
name-based and may mix model roles; total category overlap is negligible.
The dense category includes shared FFN and Engram projections. Routed FFN
splits into35.067s compact gate/up,22.302s compact down,15.012s native and
3.519s preparation/combination. Other GPU work includes9.949s conversions,
5.415s hyperconnections,4.248s copies/fills and3.757s normalization.

|Component|Measured seconds|ms per aggregate token|Illustrative1600TPS budget, seconds|Required reduction|
|---|---:|---:|---:|---:|
|Routed expert FFN, including preparation|75.900|1.1581|16.384|4.63×|
|Dense GEMMs, including shared FFN|34.865|0.5320|13.107|2.66×|
|KV attention|33.131|0.5055|4.915|6.74×|
|Indexer and selection|2.133|0.0325|1.311|1.63×|
|Other GPU kernels|24.596|0.3753|3.277|7.51×|
|Outside GPU kernel intervals|18.090|0.2760|1.966|9.20×|
|Total|188.714|2.8796|40.960|4.61×|

The budget column is a **requirement sketch, not a forecast**. It sums to
40.96s for65536 tokens. The actual four-by128K target still requires524288
fresh tokens within327.68s. These short-run component times cannot simply
be multiplied by eight: indexer work, causal row pruning, cache working sets
and adaptive expert residency change with context.

The source-derived useful dot work is18.993277GF/token in this16K/1024 plan,
and18.401704GF/token for128K/1024.1600TPS needs29.442726 usefulTF/s at128K,
before scalar operations, conversion, padding, memory movement or dispatch.
The measured large synthetic FFN reaches14.58TF/s, while the real profile's
routed work divided by its75.90s is about8.0TF/s. This difference is not yet
attributed to one cause; batch sizes, actual routing and residency differ.

The illustrative FFN/dense budgets demand roughly37/40 usefulTF/s in those
components. Raw rotating-operand WMMA reaches43.5TF/s without memory/codec
work; practical library GEMMs measured roughly20–24TF/s. Thus the1600TPS
goal requires broad improvements approaching raw issue throughput and major
reductions in non-GEMM overhead. Four concurrent requests do not themselves
multiply the hardware's prefill compute capacity.

## Decisions from this profile

Attention is the largest individual kernel:30.950s. Its useful QK/PV work
amounts to roughly3.3TF/s across the attention category, substantially below
the matrix probes. The next focused experiment is a properly vectorized,
tiled attention path with better query/probability locality. A small prototype
now measures1.47–1.49× faster than padded fused attention after fixing scalar
loaders and PV raster order. This is not an integrated speedup and requires
additional scratch ownership/quality validation before serving use.

The IQ2 signed-LUT experiment was numerically exact but5–11% slower; it is
not enabled. Compact allocation topology testing found no1.5–2× VMM-versus-
hipMalloc gap at4096rows. Persistent MXFP8 decoded-weight caching has only
a1.7% historical wall-time upper bound and would consume substantial memory.
Neither is the primary optimization path.

Raw trace files remain machine-local with hashes in `raw-receipt.json`.
The clock calibration establishes negligible current-boot BOOTTIME/MONOTONIC
offset; SDK GPU correlation itself was not independently calibrated. Timing
perturbation has not been isolated against a matching unprofiled control.
