# Corrected marked Q4_K proposer: rejected

The existing converter produced a new diagnostic dense-only Q4_K MTP artifact in 8.40 s. All 25 source MXFP8 dense tensors retain explicit FP8 activation-origin metadata, so reference_linear=1 still applies the source activation simulation. The 54 untouched tensor payloads are byte-identical by independent SHA256 comparison; original typed metadata is unchanged. Target weights and strict target verification are unchanged.

The existing serving-cache chronological tool and head-only replay completed both phases: 52 cold and 26 continued states, three complete chronological passes each, then 52/26 head cases. All repeats were exact. Phase-local owners, original feature overlap/position validation, and original target labels were preserved. Native outputs from the preceding proven byte-exact chronological run were reused as the baseline; native was not rerun concurrently, so small timing differences are cross-run measurements.

| Metric | Cold | Continued |
| --- | ---: | ---: |
| Native incremental core mean, ms | 6.84458 | 6.74573 |
| Marked Q4_K incremental core mean, ms | 7.01868 | 6.91353 |
| Q4_K head mean excluding first case, ms | 2.17936 | 2.18518 |
| Uncensored labelled states | 51 | 25 |
| Recorded native accepted proposals | 75 | 36 |
| Q4_K conditional accepted proposals | 70 | 37–38 |
| Native / Q4_K first target hits | 43 / 41 | 20 / 21 |

The core is about 0.17 ms slower, with worse cold yield. No full-model qualification is justified. The continued upper bound includes an unobserved second target after a corrected first proposal; it is not a fabricated gold label. These are same-state conditional bounds, not rollout acceptance or TPS. Final rounds are censored.

Initialization is separate: Q4_K first-window core times across three passes were cold 113.246/17.139/18.089 ms and continued 113.456/18.236/17.823 ms. They are excluded from the incremental means. The first 128 features are initialized as one projection; prior serving history is not reconstructed.

Artifacts: `/home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1`. Attached scripts are the actual executed commands, using existing root binaries and shared flock. Source activation settings were reference_linear=1, reference_qat=0, input_rms=0; MTP host mapping enabled, swap disabled, OMP threads 32. No full target model was loaded. Native baseline artifacts are `mtp-chronological-native-q8-marked-v1`; the comparator joins the original 78 hard-state captures by source identity and preserves target_known labels.
