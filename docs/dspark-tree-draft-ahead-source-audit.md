# DSpark tree and draft-ahead source audit

There is reusable proposal/head infrastructure, but no ready DS41 strict tree verifier. This is a source-only audit; no runtime options, GPU work, builds, or new performance measurements were performed.

## What exists

- `common/dspark_head.h:100` declares `dspark_markov_project_topk`; its definition in dspark_head.cpp:999 has no runtime caller. It runs a Markov chain graph, reads full vocabulary logits for every row into a pageable host vector, and calls `extract_draft_topk`. Later-position Markov biases follow the **main argmax path**, not independently conditioned sibling prefixes. The working-set exclusion of this dormant API is deliberate: its graph, logits and top-K outputs are not admitted by the normal-serving estimate.
- `common/ddtree.h` provides tree construction, conditional proposal construction, parent/DFS metadata and strict posterior path following. This is generic infrastructure, not a DS41 numerical/state implementation.
- `common/dflash_target.h:91` defaults `supports_tree_verify` to false; verify_tree and rollback_to_tree default to failure. DeepSeek4DFlashTarget does not override these, and the actual paged DSparkTargetOperations interface exposes only contiguous verify(tokens,position), commit(retained_rows), and cancel.
- The greedy fused head already has an optional top2-logit-margin branch (dspark_head.cpp:455). It constructs top2 IDs internally but exports only the margin. This is a much smaller potential diagnostic extension than activating the full dormant top-K host-logit API.

## Why causal masks alone are insufficient

The paged graph path with prefix snapshots explicitly requires every lane in the same slot and `positions[t]=positions[0]+t` (deepseek4_graph.cpp:11287). Siblings share a logical depth/position and need ancestor-only attention, so they do not satisfy that contract. The apparent `paged_tree_meta_arena` reference is a generic graph-storage field in an invariant check, not a DS41 tree builder.

DS41 also has branch-dependent ratio4/ratio128 compressor/indexer state, HC state, captured drafter features, Engram token-history keys, and adaptive observation/sample journals. Existing rollback images represent **chronological prefixes**, and retain_prefix restores one of those images while removing a rejected suffix. A tree requires branch-specific states and accepted-path compaction/selection, including siblings crossing compressor boundaries; it cannot use a flat DFS node index as a retained-prefix count. Native expert resident leases protect weight lifetimes but do not solve these state semantics.

A real tree integration must supply admitted node/ancestor metadata and state owners, fork/isolate each branch's KV/compressed/indexer/HC/Engram state, verify the branch-conditioned target rows, commit only the chosen ancestry with matching features/journals, and preserve cancellation/pressure rollback. Normal graph/pool/head estimates currently exclude those extra owners. Existing maintained chain accept/reject fixtures would need independent sequential-path tree oracles, including ratio4/128 and page boundaries. This is a substantial engine feature, not a dispatch flag or a small head change.

## Draft-ahead is not already consumed

`deepseek4_dspark_draft_forward_async_reuse_context` simply calls the existing cached forward with context upload disabled; its comment allows one-step-stale proposal context because exact verification would still protect target correctness. Its only speculative-loop caller is the explicit `LUCE_DS4_DRAFT_OVERLAP_PROBE` path. That path requires an independent drafter backend, duplicates the current draft, waits immediately after target verification, and discards the output. It does not select a next-round seed, retain/reconcile a predicted branch or reuse those hidden states for actual proposals. A real draft-ahead pipeline needs seed matching, proposal/state ownership, stale-context accounting and a measured contention benefit on this shared APU.

## Is a tiny strict top2 tree promising?

A width3 tree containing seed plus two depth1 alternatives emits at most two new outputs per round (one accepted child plus target bonus). The exact current profile's linear q3 achieved127/62=2.048 cold and63/28=2.25 continued outputs per round. Thus that particular same-width shallow tree cannot improve those observed yields even with perfect top2 coverage. A width4 tree preserving a two-deep main chain plus a first-depth sibling can recover one extra output when the target's first choice equals that alternate. Its expected extra yield is that alternate-hit probability, but its fourth target row and branch state processing have a cost. This is not the previously tested wider **linear** chain; no current top2-hit measurement supports a benefit claim.

The smallest useful next evidence, before any tree engine, would retain first-candidate top2 IDs in an explicitly untimed diagnostic from the existing optional head branch, join them to the target posterior on the unchanged committed prefix, and measure how often the alternate rescues a first-depth rejection. No stale main-path later-position top-K values should be presented as branch-conditioned coverage. If alternate-hit yield cannot pay the measured extra row cost, the tree proposal is rejected without a broad implementation.

The campaign and current runtime tests contain linear-width, rollback, confidence and replay coverage, but no DS41 tree implementation/caller or recorded tree performance qualification was found. This supports “not implemented/tested here,” not a claim that tree speculation is inherently invalid or cannot preserve quality. Strict target verification can preserve quality once all branch/state semantics are correctly implemented.
