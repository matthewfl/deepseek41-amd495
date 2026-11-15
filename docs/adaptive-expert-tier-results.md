# Adaptive expert residency: qualification results

Status: the small serving test has passed; the full Pi qualification is in progress. This is not yet a completed Pi result.

The full DS41 profile can keep less-used experts in IQ1 and promote frequently selected experts to the official native FP4 representation. Each expert needs one ready resident version. Preparation runs in the background; publication uses the replacement only after it is ready, and the old storage remains alive until GPU readers finish. A native expert does not retain a permanent low-bit fallback.

## What the precision numbers mean

The target is the fraction of **expert selections** served by native FP4, rather than the fraction of all experts stored as FP4. Six experts are selected per layer and token. Committed journal counters report total selections and native selections exactly; the remainder includes both IQ1 and the initial compact representation. They do not provide a historical IQ1-versus-IQ2 selection split. Current residency and historical selection counters are separate measurements.

IQ1_S is about 1.56 effective bits per weight, not an exact one-bit encoding. Native checkpoint FP4 includes scales, about 4.25 bits per weight. For one full-size expert (three matrices), charged payloads are 6,914,048 bytes and 18,800,640 bytes respectively.

## Small real-serving test

Build `24052c1d` used the normal user service, unchanged hardware power mode, no manually pinned expert roster, and no manual page-cache eviction. Four coding prompts were repeated with 512 generated tokens per request. Five warm-up requests were followed by twenty minutes of idle background adaptation and then the measured request phase.

| Measurement | Result |
|---|---:|
| Measured requests | 57 |
| Measured request-phase duration | 2,014 seconds |
| FP4 selections over the whole measured phase | 2,984,304 / 7,049,774 = **42.33%** |
| FP4 selections over the final four requests | 246,388 / 491,030 = **50.18%** |
| Weighted decode throughput during measured phase | 14.70 tokens/s |
| Native experts resident at the final snapshot | 1,109 of 15,360 |
| IQ1 replacements resident at that snapshot | 3,065 |
| Expert demand waits / missing original groups | 0 / 0 |
| Expert load failures / process swap bytes | 0 / 0 |

The final window passed the pre-Pi gate. It does **not** mean cold-start serving achieves 50% immediately. Preparing the resident tiers took substantial time, and the whole-phase number includes that adaptation cost. The short prompts also do not establish long-context performance or general task quality.

There is useful locality: the midrun cumulative distribution required 981 experts to cover half of selections. The top 1% / 5% / 10% of experts covered 18.19% / 44.66% / 60.68%. These are hindsight statistics, not a guarantee for another workload.

## Memory accounting

The final small-test snapshot retired 41.54 GB of original storage. Remaining original payload was 111.34 GB, native payload 20.85 GB, and the physical preparation pool 21.21 GB. Their sum was about 153.40 GB. Logical replacement payload was 42.04 GB; it must not be added again to the physical pool/native totals. The pool includes the pinned IQ1 output allocations retained as active expert versions, plus bounded preparation backing.

The original physical allocations contain pairs of experts. Both need ready replacement coverage before an original pair can retire. This is why scheduling, physical retirement credit, and temporary preparation backing are part of the mechanism, rather than simply evicting a pointer.

## Corrections found during qualification

- Physical preparation backing is reserved before optional growth, and retirement credit is granted only after successful physical frees. Historical surplus is not spendable twice.
- Consumed authenticated source payload pages receive best-effort page-cache hints, avoiding a duplicate cached source footprint and allocation/compaction pressure. Model identity checks and pressure thresholds remain intact.
- Pressure samples account for queued demotions and old payloads retained by readers. Recovery cancels only obsolete pressure-origin work, rather than letting a downgrade backlog drain useful native experts indefinitely.
- An initial Pi attempt exposed an omitted IQ1 format in bulk-prefill journal capture and validation. Commit `9bcb2c3c` admits the supported 1/4/16 format domain while keeping native counters FP4-only. The regression failed before the fix and passes after it.

## Full Pi test

The first attempt (`pi-5`) stopped on the journal omission described above. It is not a successful qualification.

A fresh cold process after the fix (`pi-6`) completed eight assistant/tool-use responses without an inference error. It was stopped early, as permitted, because its cumulative FP4 share remained below target after about half an hour. The recorder observed **7,657,052 native / 24,435,723 total selections = 31.3355%**. Its final recorder snapshot had 938 native experts, zero demand waits/missing groups/process swap, and no pressure-owned downgrade intents. This is an incomplete Pi review and a measured cold-adaptation result, not a passing full Pi test.

Pi-specific routing remained concentrated: top 1% / 5% / 10% of experts covered 17.76% / 44.03% / 59.28% of selections; 1,022 experts covered 50% in hindsight. At 751 resident native experts, optimal static coverage was 43.58% and approximate coverage of the observed native roster was 41.14%. This supports insufficient prepared capacity and warm-up lag as the main explanation for the cold result, rather than uniform routing. Static hindsight coverage cannot retroactively change the measured cumulative precision.

A warmed rerun (`pi-7`) used the same process after 1,553 seconds of background preparation from actual Pi usage, reaching 1,401 native experts. It completed two assistant/tool-use responses, then stalled on repeated `owner_release` waits for more than 210 seconds. It was stopped after metrics and thread stacks were captured. Its fresh recorder measured **353,271 native / 808,416 total selections = 43.6992%**; this is an incomplete failed qualification, not a passing warmed result. At the stall there were 1,488 resident native experts, zero expert demand waits/missing groups/swap, and a healthy preparation pool. Available memory was 18.216 GB against an 18.270 GB unallocated reserve. Investigation found that workspace reclamation requested a sole-copy downgrade while its control freeze prohibited the background preparation needed to produce that replacement. The scoped correction passes a regression that fails without it, including queue/output starvation and reader-held retirement. A new full Pi run is still required after restart. Cold and warmed measurements remain separate.

A fresh retry with the owner-control correction (`pi-8`) progressed through seven response records, then failed admission because the original-weight VMM arena became unhealthy during retirement. Its final measured FP4 share was **4,980,591 / 15,700,330 = 31.7228%**, with 720 native experts resident. This is another incomplete qualification. Investigation identified the silent same-address reservation path for retired original groups; commit `2e321c4e` adds explicit permanent covered-group retirement and passes a driver-error regression that fails with old headers, plus the actual catalog fixture. Full Pi requalification is still pending. There were no expert demand waits, missing groups, process swap or source reloads in the post-error snapshot.

With both corrections, the next cold retry (`pi-9`) was stopped early below target after eight response records: **4,543,836 / 14,220,150 = 31.9535%** native FP4 selections. The final snapshot had 749 native experts, a healthy catalog and preparation pool, zero expert demand waits/missing groups/process swap, and 17.24 GB of original retirement. This is an incomplete cold-adaptation result, not a passing full review. The same server is being retained for a bounded idle adaptation phase (`pi-10`): up to 45 minutes, using only observed Pi usage, with a 1,600-native-expert trigger before an unchanged fresh Pi run. At the 45-minute cap the run will start with the actual ready roster even if that operational count trigger is missed; the selection-share target remains unchanged. Native count is an operational readiness trigger, not a manually pinned roster or a runtime precision-policy setting.

Pi-9 locality gives a sharper bound for that cold result: the busiest 1% / 5% / 10% of experts covered **21.20% / 49.81% / 64.51%** of selections; 776 experts were sufficient for 50% in hindsight. Even a perfect fixed roster of 749 experts would cover only 49.31% of that workload, while an optimal 1,600-expert roster would cover 65.40%. The actual cold roster started much smaller and adapted online, so its measured 31.95% cannot be replaced by those hindsight percentages. These data support warming more resident capacity; they do not prove the next workload will exceed 50%. Evidence: Pi-9 `locality-final.json`.

## Warmed Pi-10 — in progress

The same server began the unchanged Pi script after **2717.45 seconds** of idle adaptation, with **1,424 native experts**. It started at the declared time cap rather than the missed 1,600-expert count trigger. A fresh recorder excludes prior cold and idle work.

An interim snapshot after 21.9 minutes measured **5,515,979 / 9,734,073 = 56.67% FP4 selections**, with 1,976 native experts resident. The catalog and transition pool were healthy, with zero expert demand waits, missing groups and process swap. This is a partial result; Pi's review and completion marker are still pending. Throughput is variable and has not been established as an improvement over prior configurations. Evidence: Pi-10 `interim-warmed.json`; final counters must supersede this snapshot.

## Evidence and limits

Small-test artifacts: `state/qualification/adaptive-tiers-20261115-small-5/`, including `requests.json`, `precision.json`, `final-metrics.json`, `final-usage.json` and `locality-midrun.json`. Focused CPU and GPU regression logs are under `state/qualification/single-tier-integration-20261115/`. The chronological investigation, including failed runs, is in [the work log](adaptive-expert-tier-work.md).

This work verifies residency transitions and selection precision. It does not establish full-model reference equivalence, and IQ1 sampled-input recalibration currently defers to the existing supported maintenance formats. Fast IQ1 preparation is not persisted for reuse after restart, so cold preparation remains a limitation. The normal path retains ready expert coverage; this report does not claim a guarantee under arbitrary process-wide metadata allocation failure.
