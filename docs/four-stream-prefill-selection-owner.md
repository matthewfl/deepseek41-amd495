# Prefill selection owner correction

The v5 first-512-row prefill failed because its cache constructor allocated a
shared index-selection column for every configured context token. The startup
prefill proof instead charged the maximum chunk width, with the existing
10240-column minimum. This was an allocation-policy mismatch, independent of
draft weight ownership, host guard, or phase handoff.

Actual model geometry is I32[512+2048,columns]. The full constructor selection
was 4110417920 bytes (3920MiB); the proved chunk-local selection is 104857600 bytes
(100MiB). The uncharged difference was 4005560320 bytes. Merely adding that to
the ledger would increase the phase floor to 11017089024 and total mandatory
workspace to 16652783616, exceeding the launch's available baseline margin.

The adaptive stager now explicitly requests its authenticated maximum chunk
width when constructing the cache. Legacy constructor callers retain their
full-context allocation. The existing minimum 10240 columns remains, so this
does not reduce the proved chunk owner or its headroom.

A band sets selection_columns=rows, and each slice uses selection_first=offset
within that band. The source layer publishes these columns and follower layers
consume the same columns before the band is retired. A later chunk starts its
own offsets at zero. Runtime guards enforce rows<=admitted maximum and
0<=offset<=offset+count<=band columns<=admitted maximum, preventing unexpected
selection growth in the adaptive path. Canonical compressed KV and context
capacity remain 401408; only the reproducible band selection scratch changes.

The CPU fixture checks exact buffer-type metadata sizes, all query tiers,
three successive band-local source/follower schedules and malformed slices.
The actual phase engine fixture now forces a 64-row chunk ceiling, exercising
multiple chunks against its existing serial token/cache/feature references.
The latter requires the parent's separately coordinated GPU test; CPU checks
alone do not establish numerical equivalence.


## Prefix checkpoint accounting during the full run

The first V6 long prefix logs `inline-snap ... bytes=432697856`. This is a
conservative retained-size estimate, not an additional physical allocation.
`estimate_prefix_store_bytes` in `deepseek4_seq_prefix.cpp` includes canonical
compressed page payload even when shared. Prefix capture retains full-block
references through `PagedKvPool::retain_prefix`; at most the last partial block
is copied into the already allocated paged pool. Retained pages reduce free
blocks but do not expand the pool's bank allocation.

Each checkpoint separately owns state, one-plane scratch and cloned features.
The existing twelve-owner budgets cover 64,831,488 bytes for checkpoint
state/scratch and 94,371,840 bytes for MTP prefix features: about 12.65 MiB per
checkpoint, not 432 MiB of additional memory. The zero persistent-session quota
refers to separate nonpaged snapshots. This source audit resolves the apparent
large checkpoint allocation; it does not establish completed decode throughput.
