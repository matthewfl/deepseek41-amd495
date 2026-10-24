# Full draft head and4K shortlist: hard captured states

Rejected as a larger-yield opportunity on this cohort: full BF16 and4K produce **identical complete two-proposal chains** to1K in all52 cold and26 continued captures, including final censored states. Thus they correct no observed neural proposer failure. This extends the prior easy32-capture result to the actual diagnostic cold/continued stream, but is not a universal recall proof.

After censoring terminal rounds, cold51 states contain75 accepted proposals and43/51 correct first proposals; continued25 contain36 accepted and20/25 correct first proposals. Both alternate heads have exactly the same accepted prefix, so there is no changed-context label uncertainty here. Given identical yields, positive extra head cost loses conditionally; neither variant warrants another full-target qualification.

| Head mode | Cold median ms | Continued median ms |
|---|---:|---:|
|1K|2.134|2.187|
|4K|2.631|2.589|
|Full BF16|6.660|6.514|

These are component wall times including scalar confidence, excluding the first case's graph setup. Runs used sequential candidate order1K→4K→full, not ABBA; timing differences are descriptive, not a precision performance claim. They agree with the prior roughly+.45ms4K/+4msfull budget, and there is no compensating yield improvement.

Build and all six bounded calls held `/home/llm-server/.cache/ds41-gpu.lock`; target built with32threads in two incremental steps. Every call exited0 in.46–.82s including weight setup; no target/model-body load or production change. Model/head/source/binary/manifest SHA256 and exact commands are in `provenance.json`; output hashes and full-chain equality/timing statistics are in `timing-and-output-hashes.json`.

Raw JSONL/stderr: `~/.cache/ds41-runs/decode17-draft-head-hard-cohort/`. Source binary revision12d87f5. Inputs: `decode17-q3-seed-block2-confidence-capture-v1/drafts/{cold,continued}/manifest.json` and `mtp-current-phase-screen.json`. Comparator output is retained in `comparison.json` with explicit144ms/+4ms/+.45ms mechanical cost scenarios; it makes no rollout TPS claim.

Reproduce each phase/mode with `ds41-bench-draft-vocab HEAD MTP --stream-batch MANIFEST CANDIDATES` (0/1024/4096), then `bench/draft_head_phase_compare.py --screen SCREEN --replay JSONL... --output RESULT`. Four CPU label-validity tests previously passed. Shared lock was released after all runs and hashes completed.
