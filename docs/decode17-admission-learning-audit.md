# Admission and idle learning audit (2026-10-23)

CPU source and existing artifact audit; no new model load, GPU work or performance claim.

## Workspace borrowing

`OptionalWorkspaceLoans` loans bounded pinned snapshots and quality/MTP scratch, not native hot expert growth. Its contract requires actual freed storage or verified never-materialized promises, fresh physical headroom after fixed reserve, and no pause/transition. `acquire_workspace` refuses while loans remain; it never credits promised eviction. The decode subset is 256 MiB and starts fully committed. `ReserveOnlyReplacement` permits recycling only the episode-entry physical footprint, explicitly excluding unused limits, pending reservations and later growth. Therefore no existing switch safely converts the approximately9.6GB future-workspace reserve into hot expert growth. Supporting this would require new reclaimable-payload ownership plus physically completed mandatory-workspace reacquisition before prefill. Removing reserve-only protection would weaken the existing capacity contract.

## Existing compact learning

`SampleWorker` keeps at most8 focused expert banks,24 records per bank, at most2 samples from one request, and starts idle evaluation after2seconds without foreground generation changes. Record processing is not training. `WorkerBridge` first freezes at least2 independent validation requests, then requires at least2 new training and2 new validation requests at a later generation. Calibration and both heldout cohorts exclude duplicate requests and activations. A two-request normal qualification cannot establish these six independent request identities merely by waiting at idle.

The learner recalibrates importance and re-encodes official expert weights to the existing IQ2_XXS gate/up and Q2_K down types. It can improve compact FFN approximation without increasing logical weight precision or memory class. It is not a direct optimizer of MTP token acceptance; lower local FFN NMSE does not guarantee an acceptance gain or full-model quality. Publication also needs available replacement capacity and normal owner-boundary publication. Native selected experts are deferred, since their tier already matches official source.

Existing evidence is limited: `.cache/ds41-runs/idle-learning-current/idle-learning.json` records136 idle evaluations,0compact publications and no persisted IDs. `.cache/ds41-runs/official-integrated/learning/final-metrics.json` records226evaluations,1compact publication and36request transitions, with a local-only quality scope. Neither demonstrates decode acceptance improvement.

The default `~/.cache/luce/ds41-expert-sidecars` contains7 manifests, all source identity prefix `0ad87da003e8`, all `quality_approved=false`:

| Layer/expert | Current incumbent→candidate NMSE | Older incumbent→candidate NMSE |
|---|---|---|
|0/282|0.18312→0.08034|0.18291→0.07986|
|0/69|0.15369→0.08038|0.15355→0.08036|
|0/197|0.11248→0.03128|0.10801→0.03102|
|1/120|0.12123→0.04488|0.12038→0.04518|
|0/131|0.11221→0.03017|0.11324→0.03026|
|0/29|0.19486→0.10519|0.19510→0.10548|
|0/112|0.14423→0.05532|0.14551→0.05505|

These are meaningful local improvements over their recorded incumbents, concentrated in two layers. Exact current checkpoint/component/incumbent binding still needs authentication. `load_candidate` intentionally returns `accepted=false` even for old evidence; only current-run independent revalidation restores local acceptance. Historical sidecars cannot be blindly installed as quality-approved weights. A realistic future experiment would first collect independent request cohorts, permit ordinary idle maintenance, inspect accepted/published counts, then compare the same heldout target quality and MTP acceptance under the resulting roster. There is no supported immediate shortcut likely to close the current decode gap.

## Speculative work

The current fixedq3 target computes3 rows per round. Replayv2 cold58rounds/127outputs entails174targetrows,47discarded suffix rows (27.0%); continuation32rounds/63outputs entails96rows,33discarded (34.4%). These are rejected speculation, not duplicated target calls. The strict path reads target argmax IDs without requesting all logits.

The draft always processes the checkpoint's5-row noise block before selecting q_step_cap. This is not safely shortened: draft attention is noncausal within that block, so the retained query rows consume future noise-row K/V at every layer. A final-layer-only query/output/FFN prefix prune could retain all K/V and preserve requested outputs, but saves only part of the last of3 draft layers. Existing logs put draft≈10ms, head≈2.2ms and target verify≈145ms per round. Even eliminating all draft/head work is insufficient alone for the required decode improvement; a partial final-layer prune is not the next major lever. The final output cap is applied after draft/head, wasting one tail round's proposal work when only one output remains, a bounded request-end effect.
