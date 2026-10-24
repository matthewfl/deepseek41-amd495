# Public tree and development archive

The pre-cleanup implementation and investigation are preserved on `develop`.
`master` keeps the maintained server, tests, useful developer tools, public setup
instructions and selected benchmark evidence. Runtime dependencies were checked
before removing code: shared Qwen/PFlash/Laguna helpers are still used internally,
so their names do not make them safe deletion candidates.

The cleanup removes an unreachable Bailing graph implementation and a never-set
model flag, obsolete server environment mutations, rejected standalone probes and
chronological documentation from the public tree. Their originals remain in Git.
It also makes MTP/two slots the configuration defaults, registers correctness
fixtures under the GPU-test option, uses the shared portable diagnostic lock,
adds CPU-only CI and retains third-party licenses under Apache-2.0 project licensing.

No model, prepared artifact, state directory or measured numerical kernel was
replaced as part of this cleanup. Published benchmark receipts identify their
original measured build; source cleanup is verified with rebuilds, CPU tests and
focused GPU fixtures rather than claimed as a new throughput measurement.

Validation after cleanup: the native server and checkpoint converter build; all
96 CPU CTests pass; all five focused GPU fixtures pass (eager replay, Engram
prefix, 64K paged MTP target, static norm mirrors and batched vocabulary). These
synthetic checks do not replace a full-model throughput or quality qualification.
