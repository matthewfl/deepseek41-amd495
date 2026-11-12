# Research archive

Master contains the supported server, tests, launch tools, current reports and
benchmark sources referenced by its build or tests. Historical prototype probes,
raw profiles and intermediate plans remain in develop and the immutable
`archive/research-20261112` tag (commit `259a5036f8bd196d63cb644a0f9d754bcb7bfa02`).

To read a historical file without changing the working tree:

```sh
git show archive/research-20261112:docs/evidence/PATH/FILE
```

For a complete research checkout, create a worktree from develop or that tag.
Some historical performance reports retain archive locators instead of links to
raw files on master. Reproduce those experiments from the research tree.

Unique benchmark branch tips are retained in the `archive/bench-*-20261112` tags.
The local cleanup also preserved untracked research files outside this checkout;
no model weights or runtime state were removed. New qualification output belongs
under ignored state/qualification or an explicitly selected external directory.

On the development machine, the complete pre-cleanup docs and benchmark folders,
including untracked captures, are at
`~/llm-lab/archives/ds41-serving-20261112`. Its manifest records the source revision.
A small timing-parser log fixture was relocated into tests/fixtures so the test
no longer depends on a historical capture directory. Transitive Python fixture
imports are retained and checked by the standard CPU suite.
