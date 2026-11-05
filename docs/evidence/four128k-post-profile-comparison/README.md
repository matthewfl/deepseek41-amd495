# Post-optimization full128K comparison (prepared, not executed)

The new native392757 / launcher43437 / controller73743 / sampler45747 run was LIVE at preparation. No new raw trace or growing metrics were analyzed. Only the tiny CPU selftest ran; no build/GPU work. Wait for parent's authoritative normal exits and finalized receipts.

After completion, run the existing artifact analyze.py and analyze_bands.py first, then:

```sh
python3 bench/compare_full128k_profiles.py \
 --old /home/llm-server/ds41-benchmarks/prefill1000/four128k-current-marker-profile-v1 \
 --new /home/llm-server/ds41-benchmarks/prefill1000/four128k-post-profile-optimizations-v1 \
 --output /home/llm-server/ds41-benchmarks/prefill1000/four128k-post-profile-optimizations-v1/comparison.json
```

The comparator refuses nonzero/missing terminal receipts, still-live authenticated native, cached/missing prompt tokens, non2048/fallback paths, absent four-member formation, nonclosing band partitions, configuration mismatch, or added HIP/gprofng trace. Both sides must contain four fresh131072-token prompts (524288 total), same401408×4/T2048 configuration and original kernel+marker protocol.

Report whole wall/TPS and global GPU union separately from family unions. Aggregate the five attention families once; retain individual components too. Per-band marker shapes and closure, runtime/DSO receipts, environment differences, mapped/arena/fallback log excerpts, clock uncertainty and request-window sampled clocks/power are preserved for review. Telemetry is read only after completion; sample coverage is explicit. Committed-journal native/total deltas are recorded with their limited scope and cannot normalize every layer's format mix.

The old profile measured388.240 aggregateTPS. The new run changes multiple validated paths (native packets, indexer key reuse, strided output-A conversion); this is not an isolated causal ablation. Routes/version mix, physical mapped backing and clocks may differ. Family unions can overlap and do not sum to the global union. Kernel absence may contain SDMA activity. No measured new result is claimed here.
