# Decode-only workspace credit and native-expert coverage audit

Do not implement a new workspace loan on current evidence. Extra native residency can cover a substantial fraction of routes, but also increases expert weight traffic materially; no measured acceptance gain pays that cost yet. The existing256MiB snapshot loan is not an existing switch for multi-GiB native growth.

Before the interrupted turn, the CPU-only script completed analysis of eight existing q3 target-verification route captures across all40 layers. On resume, all eight source hashes were revalidated unchanged. Safety functions were checked against authoritative root source at `62aa072`; no GPU/build/model load or capacity change occurred. The captures contain5,760 nonzero route slots and1,338 distinct layer/expert pairs. They include speculative/rejected lanes and the same notebook continuation family, not independent committed-only workload samples.

## Coverage and bytes

Each native FP4 expert's three projections plus scales cost18,800,640 bytes (17.93MiB). Existing IQ2_XXS gate/up plus Q2_K down cost9,953,280 bytes. The compact baseline stays resident when a native version is added, so residency growth charges the **full native18.80MB**, not merely the8.85MB precision difference. Computation's additional per-route weight payload is8,847,360 bytes.

Actual native-format route coverage across the captures was6.06% (6.13% of absolute route-weight mass). A fixed roster selected by route frequency gives:

| Native expert count | Native payload | In-sample route coverage | In-sample route-weight mass | First4-window ranking, last4 route coverage |
|---:|---:|---:|---:|---:|
|72 |1.354GB |20.09% |22.54% |18.09% |
|80 |1.504GB |21.75% |24.48% |19.41% |
|128 |2.406GB |30.24% |33.10% |27.43% |
|256 |4.813GB |48.54% |52.94% |43.13% |
|500 |9.400GB |73.39% |76.73% |64.55% |
|580 |10.904GB |78.85% |82.14% |68.51% |

The in-sample roster uses future route counts and is a hindsight ceiling, not deployable policy. The chronological first4/last4 split avoids that future-ranking leakage but is still one correlated request family. Ranking by absolute weight instead changes the top500 in-sample mass to78.12%, not a quality/acceptance prediction. Global top80 spans34layers; top500 spans all40. The JSON includes every layer's counts and uniform per-layer bounds.

Growing80→500 native experts requires7,896,268,800 additional payload bytes before metadata, pending replacements and retired/live leases. The apparent~9–10GB workspace obligation is not all newly available physical memory: the authoritative terminal pinned-profile snapshot had12,528,812,032 workspace-capacity bytes,3,065,249,792 physically materialized, and9,463,562,240 unallocated promised bytes. Host reserve remained8GiB and physical headroom was sampled separately. These are that snapshot's values, not a fresh free-memory or safe-credit estimate.

## Performance tradeoff

Using the observed6.06% native fraction versus chronological top500's64.55%, a simple no-reuse q3 payload calculation across40×3×6 routes rises from7.552GB to11.278GB per round: **+3.726GB/+49.3% expert bytes**. At the previously measured226GB/s this alone takes at least16.49ms additional traffic time (14.55ms at an ideal256GB/s). Reuse/cache behavior can change that estimate; this is a payload comparison, not a synchronized round forecast.

Existing maintained whole-pipeline q3 component evidence (`expert-q2-four-rows-pipeline-2026-10-22.csv`) measured native2.085ms versus compact1.016ms for disjoint routes, and2.045ms versus.909ms under complete overlap. Thus native formats are not a faster decode tier. Extrapolating the coverage change to a~50ms FFN bucket suggests an order20–25ms penalty, but that extrapolation is unmeasured. Against a~157ms round, a10–16% acceptance/yield increase might be needed merely to preserve TPS; reaching17TPS from~14 would require a much larger combined gain. More source-accurate target experts may affect MTP agreement, but these route-only captures contain neither alternative full-model outputs nor causal acceptance evidence. They cannot establish that gain.

A cheaper precision-policy question exists before any multi-GiB loan: first4-frequency-ranked80 experts cover19.41% of heldout routes versus the observed6.06%, using the same payload class/capacity. This is only a bounded opportunity to investigate ranking stability and quality; it does not justify installing a hindsight roster or changing existing admission/quality policy.

## Safety boundary

`MtpDecodeWorkspacePhase` credits at most256MiB of **actual trimmed storage**, for the legacy full-snapshot path, and reacquires it before its owner exits. The current paged bounded-rollback path does not invoke this as a general decode phase. `OptionalWorkspaceLoans` can account explicitly released reservations, but its present optional quota and consumers are snapshots/quality/MTP scratch. Native `work()` independently reserves host+futureMTP+the maximum unallocated mandatory-bank promise before admission, and reserve-only policy preserves its episode-entry physical ceiling. Releasing a separate optional-loan counter does not release this native worker's obligation. Blindly subtracting the prefill promise would violate that contract.

A legitimate new mechanism would need all of the following before it could be considered safe:

- Derive a complete decode obligation for all supported widths, rollback/session/MTP/retained-graph owners; release only the verified difference from prefill, without raising the existing overall cap or double crediting a loan.
- Give every borrowed native payload explicit revocable ownership. Before any prefill/image/restore/pressure transition, stop new loans/publications, cancel pending loads, publish compact demotions on the owner, and wait for actual use events, resident leases and background storage retirement. Only actual released physical ownership can satisfy reacquisition.
- Restore the complete mandatory prefill promise and obtain a fresh physical admission sample before admitting prefill work. Existing `acquire_workspace` correctly refuses outstanding loans; neither requested eviction nor an asynchronously queued `releases_` entry is a receipt.

These are a new phase/ownership policy, not a knob or a cap increase. `publish_ready_versions` also admits only two versions per call; moving hundreds of20MB experts entails substantial IO and owner-boundary publication, so full desired coverage would not appear immediately in a short128-output decode. Existing prefill readiness, severe-pressure cancellation and adaptive publication must remain supported.

`audit.py` reproduces the coverage table from existing small route JSONs and records their SHA256s. It reads no weights. The earlier `docs/decode17-admission-learning-audit.md` remains the baseline contract explanation; this report adds quantitative coverage and cost evidence rather than reopening an unproven large implementation.
