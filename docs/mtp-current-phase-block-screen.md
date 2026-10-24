# Current B2 cold/continued same-state MTP block screen

This offline diagnostic favors keeping B2 for the next qualification; it does
not predict serving TPS or establish universal serving/replay equivalence.
Only the native MTP and tied vocabulary head were loaded, once; no target
weights or target forward were loaded. All78 captured states were evaluated
with B2/B3/B5 in rotated order, with one warmup and three synchronized samples
per state/block. The run completed successfully within its90-second limit.

Input run: `~/.cache/ds41-runs/decode17-q3-seed-block2-confidence-capture-v1`.
The adapter validates trace continuity, positions, accepted-prefix identities,
and the official mask token128799. Saved B2 mask embedding row1 supplies the
additional identical mask rows for B3/B5; captured feature inputs are unchanged.
Checkpoint metadata remains block5; the explicit forward override selects the
actual block. Final rounds are censored in both phases. First-token labels
come from actual emitted target outputs; second labels are used only on the
recorded accepted-first branch. New first-correct branches have unknown second
labels and contribute bounds, rather than invented targets.

| Phase, uncensored states | B2 accepted prefix | B3 | B5 | B2/B3/B5 mean forward+head ms |
|---|---:|---:|---:|---|
| Cold,51 |75|71|70|13.144 /13.984 /16.498|
| Continued,25 |36|38–40|38–40|13.166 /14.043 /16.577|

B2 first-proposal correctness is43/51 cold and20/25 continued; B3/B5 are41/51
and22/25. Both continued upper bounds include two unavailable conditional
second labels. These are fixed-state comparisons, not trajectories after
changing proposal history.

## Serving proxy limitation

The first run deliberately aborted when B2 same-block proposal parity failed
at cold042. The single authorized completion run logged mismatches and retained
an overall `serving_equivalence=false` result. B2 matches77/78 reconstructed
captured chains:51/52 cold and26/26 continued, including terminal rounds.

Cold042 has seed541, original proposals `[7239,509]`, replay proposals
`[7239,3851]`, and actual known target branch `[7239,1202]`. Both second
proposals are wrong, so its accepted-prefix count remains one. Excluding this
state gives cold50-state B2/B3/B5 prefix74/70/69, preserving the conclusion.
Replay hidden relative L2 versus captured hidden is0.27408; confidence-hidden
relative L2 is0.13308. All values are finite. This is substantial intermediate
drift; its cause is unproven. Incremental serving context projection versus
fresh128-column projection is a known arithmetic-path distinction, but these
measurements alone do not establish the cause. Do not label it a negligible
rounding difference. Mismatch-only arrays are retained in the worktree's
`build/mtp-block/output/mismatches/cold-042/`; no more GPU reruns were made.

## Reproduction and evidence

From the `perf/route-frequency` worktree (source leaf e360d81 and this followup):

```sh
python3 tools/diagnostics/prepare_mtp_phase_screen.py \
  ~/.cache/ds41-runs/decode17-q3-seed-block2-confidence-capture-v1 \
  ~/.cache/ds41-runs/mtp-current-phase-screen.json
flock ~/.cache/ds41-gpu.lock env \
  DS41_NATIVE_ROOT=/home/llm-server/ds41-adaptive-runtime \
  DS41_DRAFT_CAPTURE_MANIFEST=/home/llm-server/.cache/ds41-runs/mtp-current-phase-screen.json \
  DS41_MTP_SCREEN_BLOCK2=1 python3 tools/diagnostics/screen_mtp_block.py
python3 tools/diagnostics/summarize_mtp_phase_screen.py \
  build/mtp-block/output/results.json build/mtp-block/summary.json
```

The driver compiles one isolated TU using the existing native build flags and
libraries, without mutating that build. Actual GPU screen used current root
libraries after the paired-confidence fixture passed. Raw234 state/block
results, phase summaries, stderr and mismatch differences are in
[evidence/mtp-current-phase](evidence/mtp-current-phase/summary.json).
