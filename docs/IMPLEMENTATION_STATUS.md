# Implementation status

The complete accepted design is [ADAPTIVE_RUNTIME_PLAN.md](ADAPTIVE_RUNTIME_PLAN.md). Completion requires the integrated runtime and real model validation, not just component tests or a fake HTTP backend.

| Requirement | State | Evidence or next gate |
| --- | --- | --- |
| Native tensor catalog and exact expert reads | Component implemented | 96,085 tensors/48 shards; native main/MTP expert reads independently hash-checked; malformed catalog/source and concurrent-reader tests pass |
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

## Implemented native storage foundation

`tools/build_catalog.py` inventories all native tensors and validates complete main/MTP FP4 projection/scale coverage, FP8 scale layouts, payload extents and source paths. It reads headers, not the 510 GB checkpoint payload. Prior full-download hashes are recorded as prior verification, not claimed as newly recomputed. A SQLite catalog is published atomically and is reproducible from the original files.

The C++ `ExpertStore` loads exactly one expert's three packed matrices and scales with pread, checks source size/mtime and header hashes, and returns an immutable buffer with source identity and SHA256. It does not convert weights, preload Engram tables, or map the whole model. Shared readers support concurrent main/MTP loads. Tests cover malformed/truncated input, incomplete experts, incorrect scales, invalid IDs/paths, stale source files, corruption, atomic failed replacement and concurrent reads.

Actual main layer 0 expert 0 and MTP stage 2 expert 127 each read 18,800,640 bytes. Their payload hashes match independent direct reads using original safetensors headers. The approximately 8.5–9.8 ms probe results include allocation and hashing on buffered reads; they are not cold NVMe bandwidth or inference TPS measurements. Records: `records/native-catalog.json`, `records/native-expert-independent-check.json`, `records/component-tests.log`.
