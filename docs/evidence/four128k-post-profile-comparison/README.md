# Finalized matched full128K post-optimization comparison

Launcher43437/controller73743/native392757 are authoritatively normal0/terminal. Four fresh131072-token prompts, zero cached tokens,524288 total, actual four-member2048 cohort accepted. No duplicate raw analyses or GPU tests were run here. Parent primary/band analyzers completed normally before this comparison.

Wall1350.421419→1164.114477s; throughput388.240287→450.374950TPS,1.16004×. Kernel union1155.205112→1071.178880s (84.026233s less); outside-kernel union195.216307→92.935598s (102.280710s less). This is a three-change integrated comparison, not separate causal attribution. Reaching1000TPS still requires524.288s total, another639.826477s reduction/2.220×.

Native FFN162.776→106.509s, indexer49.560→40.733s, dense270.082→258.000s and conversions72.301→64.611s. Attention148.304→150.958s. Full current/target table and byte qualifications: [stage ledger](../../prefill-stage-ledger.md), [derived arithmetic](stage-targets.json). Source-byte proxies are not measured physical DDR.

Actual dispatch census:1305 nativeGU+1305 nativeDOWN remain; packet-loader identity comes from frozen16dace9e source/build91723 and prior actual-backend/ISA qualification, not unchanged kernel names. QK/PV4540 each remain. The new NC F32→BF16 converter runs40352 times (14.452s). CacheBtrue/F32 M32 indexer runs700 times (34.755s); uncached M32 runs92 times (5.250s). Exact selected grids/counts are in selected-kernel-audit.json. No HIP APIs were traced, so absence of hipMemcpy2DAsync cannot be asserted from this kernel-only profile; the independent actual-GGML trace establishes that API removal.

Committed-journal native route fraction26.8933%→26.2799% (total63654890→63654883, native17118883→16728468). This limited journal census is not all forward operations and cannot uniquely normalize FFN time. Exact configuration hashes match; environment differs only immutable LD_LIBRARY_PATH. Snapshot receipts preserve different runtime/DSO hashes. Both keep soft/hardNOFILE524288 and unlimitedmemlock. Reviewed backing/arena log excerpts are retained in comparison.json; same policy/configuration does not prove identical physical addresses/cache state.

Request-window sysfs power medians53.937→53.943W and clocks1.518→1.480GHz. These are sampled values, not causal performance corrections. Old process samples begin roughly474s after request start; new samples cover essentially the full request interval. Old decoded GPU telemetry has only30 late samples and no matching new decoded series. Coverage/timestamps/min/max are retained, so these must not be called matched whole-run power/clock averages.

Reproduce after finalized primary/band analyses:

```sh
python3 bench/compare_full128k_profiles.py --old /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1 --new /home/llm-server/ds41-benchmarks/prefill1000/four128k-post-profile-optimizations-v1 --output /tmp/comparison.json
python3 bench/compare_full128k_profiles.py --selftest
```

Selftest PASS exact workload/cached rejection/family grouping. The parser also drops empty numeric telemetry lists created by nonnumeric sysfs policy values; no timing data changed. The comparator refuses missing/nonzero terminal receipts, live authenticated native, nonfresh/non524288 work, fallback/non2048 paths, mismatched configuration, extra HIP/gprofng trace, or nonclosing band interval partitions. Family unions can overlap: retain global union separately. Kernel absence includes untraced DMA/SDMA and is not device-global idle. No physical-DDR saturation or universal compute-roof claim follows.
