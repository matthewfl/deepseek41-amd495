# Ordinary-chat generated state: first actual HTTP qualification

Native7f803fe,2026-10-20, context512,16checkpoint slots,128MiB separately admitted pinned quota, noMTP/experimentalprecision/pagedconcurrency. Exact preserved binary/libraries, teacher identity and launch options are in records/native-cold-export-7f803fe-execution.json. The binary includes ordinary-chat retention102f248, not just tool-call caching.

## Result

Seven semantic checks passed, no failed/unscored answers. All four continuation checks report agent_turn_cache_hit=true with cached_tokens BEYOND the preceding prompt length:

| Request | Previous prompt | Cached tokens | New prompt | Outcome |
| --- | ---: | ---: | ---: | --- |
| A immediate |48|55|71| Generated answer state reused |
| B immediate |48|56|72| Generated answer state reused |
| A after B |71|78|94| Generated answer state reused |
| B after A |72|80|96| Generated answer state reused |

Logs explicitly show immediate live-session restores with copied_kv_bytes=0. Switching sessions preserves bounded pinned state. Reuse spanned observed native expert publication; this does not prove learned-candidate quality confirmation. The client closed a stream, the server recorded client_disconnect, and a fresh nonce recovery request succeeded. No exact generated-token comparison across precisions is required.

The initial16GiB available-memory guard completed at this test boundary, minimum27.506GiB, no signals. The same owned server then ran a separately guarded bounded activation campaign and was intentionally stopped with normal exit0. Both guards completed with no signals. Terminal details are in the execution manifest.

## Separate cold-quality failure

The15-position owner job failed closed at the unchanged512MiB private guard. Actual global GPU growth878,071,808B includes675,440,128B of measured pool growth (675,433,984B cached,6,144B in use). Tracked private device128,054,400B; tracked host19,024,656B; peak196,873,104B. This identifies cached backend scratch as the dominant allocation domain. It does not authorize ignoring it: physical pool tickets must remain charged to the shared mandatory inference-workspace budget until actual free. A separate phase-bank integration is underway.

The trace does not precisely identify the failing row: the18-token code seed is a potential prefill-threshold transition after the arithmetic q1 rows. Earlier wording attributing this to the first q1 was too specific. Native-hot loading was zero at failure, so hot promotion is excluded.

This run qualifies short sequential generated-turn reuse with these explicit budgets, not fair active2/4 streams, MTP, broad quality or integrated64K500/10. Evidence: records/native-cold-export-7f803fe-http.json and source log; baseline failure retained separately. The old0263827 ancestor-only result is not upgraded retroactively.

## Activation campaign outcome

Forty requests generated3840tokens, followed by60seconds quiet, inside the480-second workload cap. Strict short-context AR decode median12.8267TPS, range12.4975–12.9211. These are incidental short-workload rates, not64K requalification. Final native publications53, hot resident188,006,400B,10hotversions, baseline coverage ready and sampler not failed/poisoned.

However,2473sample offers/727drops produced **zero idle evaluations and no calibration export**. No learned update was confirmed. A periodic idle-maintenance/generation interaction is being investigated with a real-worker CPU regression; this run does not prove background adaptation is functioning. It differs from the earlier32b188f campaign, which predated the true idle-publication pump and did evaluate candidates.

Campaign guard minimum26.424GiB, no signals; server/campaign/guard all exited0. Evidence: records/native-cold-export-7f803fe-campaign.jsonl, -campaign-summary.json, -campaign-guard.json, -final-metrics.json and -server.log. Root released the GPU for bounded component fixtures after termination.
