# Actual-model HC screen: predeclared numerical gate FAILED

The one authorized native-runtime pair completed normally, original47154: OFF GDB614707 and ON615499 exited0,290.850/290.704s process wall respectively. These durations include full model loading and profiling and are not performance samples. No further model run followed. Both prior failed startup attempts remain preserved separately. Shared locks released, known inferiors gone, GPU GTT returned~18.7MB.

Same composed selector+HC DSO686a4136…, same actual prepared model and exact native-tokenized prompt/heldout manifests, same production /opt HIP7.2/HSA1.18 maps, explicit speculation OFF. All67 external checkpoint/catalog/sidecar stat identities and all source/binary/runtime pins remain unchanged. Both actual-model initial rosters have exact fingerprint `0db5e17348d427a3d9e7d5dba39e17a5a09f89c023237c08eead79d722c1290b`. This freezes the initial ready expert versions, not a warmed serving roster; native-hot count is zero in these logs. Existing best-loaded selection policy is retained while inspection lease suppresses publication. Each arm held the admitted245760B journal backup/foreground/inspection lease across both cases; all metadata checks, exact forced16-token continuation, cache positions2064/4112, fences, graph retirement and post-freeze execution readiness checks pass. Normal monolithic Generate is a diagnostic execution path, not the paged concurrent serving engine.

## Actual dispatch coverage

SDK kernel/API/marker closure proves OFF zero HC partial/finish; ON42 of each. Each selected ON launch is joined by HIP correlation ID to its enclosing CPU layer and full-prefill ROCTX range. All42 pairs occur in science4097's2048-row subrange, two HC pre operations each at layers0..20. Systems2049 is fallback-only: all16 logits rows are bitwise equal. Thus the effective fusion-exercising numerical sample is16 science continuation positions, not32 independent active cases. The original prompt-size expectation was too broad for the normal multi-band/causal-cone planner; actual trace coverage governs the claim. No extra run was used to repair coverage.

## Unchanged predeclared eight criteria

All32 paired full-vocabulary distributions are finite; both cases commit identical heldout token IDs. Root's numerical engineering screen was fixed before observing model logits. CPU metric oracles include identical vectors, softmax-invariant constant offset, analytic3-logit KL/TV/rank flip and rank3 policy failure; the committed analyzer uses stable double softmax and preserves every failed criterion.

|Criterion|Observed|Predeclared limit|Result|
|---|---:|---:|---|
|Mean KL|0.003665825733|0.0001|FAIL|
|Max KL|0.02745964792|0.001|FAIL|
|Mean TV|0.01979395120|0.002|FAIL|
|Max TV|0.07946800077|0.01|FAIL|
|Mean heldout NLL increase|0.008095620377 nats|0.002|FAIL|
|Max heldout NLL increase|0.3038995505 nats|0.02|FAIL|
|Reference-winner candidate rank|1 maximum|2|PASS|
|Top1 changes require margin≤0.01|32/32 top1 equal|No large-margin change|PASS|

Science-only mean KL0.007331651465, mean TV0.03958790239, mean NLL increase0.01619124075; maxima equal the aggregate maxima. Its prefill seed already differs: KL0.005706742085, TV0.03193328626, NLL increase0.1429502321. Largest KL/NLL increase is step4. Systems case has zero metrics and does not dilute the failed conclusion. All full logit row hashes, every per-position metric and all eight booleans are retained.

Verdict: **FAIL_PREDECLARED_SCREEN**. Identical greedy winners are insufficient under this declared gate. This does not establish generalized semantic degradation or correctness of either model arithmetic, but it does block qualification under these criteria. No threshold was waived/refitted, no general quality claim follows from32 positions, and no full-server benchmark/deployment is justified by this result. The earlier synthetic boundary-rounding localization remains separate evidence, not a substitute quality oracle.

Reproduce offline with `python3 bench/finalize_hc_model_quality.py`, reading immutable artifacts under `~/.cache/ds41-runs/hc-model-quality-v3/run-v3`. Full32×129280 F32 logits per arm (~16.55MB), complete GDB/SDK records, maps and source pins remain there; this receipt commits hashes and analysis, not the model payload. No production source/API/default was changed by the test driver.
