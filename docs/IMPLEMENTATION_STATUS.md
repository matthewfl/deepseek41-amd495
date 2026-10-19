# Implementation status

The complete accepted design is [ADAPTIVE_RUNTIME_PLAN.md](ADAPTIVE_RUNTIME_PLAN.md). Completion requires the integrated runtime and real model validation, not just component tests or a fake HTTP backend.

| Requirement | State | Evidence or next gate |
| --- | --- | --- |
| Native tensor catalog and exact expert reads | In progress | Validate actual official checkpoint and malformed fixtures |
| Native BF16 FP8 FP4 kernels | Pending | Independent arithmetic references and hardware component timings |
| Routing collection and locality simulation | Pending | Real routing traces, cache capacity curves and combined NVMe traffic |
| Async expert cache and actual memory reclamation | Pending | In-flight references, deduplicated misses, cancellation and shrinking pools |
| Official-precision target execution and disk-backed Engram | Pending | Teacher-fidelity evaluation and complete model generation |
| Native MTP and state rollback | Pending | Accepted decode throughput and target/distribution validation |
| Mixed formats and live promotion | Pending | Lower tier keeps serving during delayed FP4 load; atomic epoch publication |
| Server-owned quantization and idle adaptation | Pending | Bootstrap without scripts, held-out improvements, restart and rollback |
| HTTP streaming concurrency and cancellation | Pending | Standard clients and 1/2/4 real streams |
| Linux pressure response and resource admission | Pending | Returned physical memory, bounded KV/workspace and foreground latency |
| Useful prefill and decode performance | Pending | Cold/warm full requests, quality tradeoffs and comparison with baseline |
| Manual launcher documentation and completion notification | Pending | Integrated acceptance audit; no autostart |

## Performance reference

The existing different-precision Lucebox configuration measured 501.25–502.76 full uncached prefill tokens/s and 11.41–11.64 actual decode steps/s at 65,553 input tokens. These numbers are a comparison point, not performance results for this new runtime. Benchmark requests remain bounded to 600 seconds; component tests precede full model runs.
