# Current status

Image support is implemented on `master` and qualified on 10 November 2026:
PNG/JPEG HTTP inputs, BF16 encoder preparation, lazy load, idle unload/reload,
concurrency, streaming and cancellation recovery. See [image results](vision.md).
The text benchmark history below predates the image workspace allowance and
should be reproduced with `model.vision = false`. The image work and preceding
performance work have been merged into `master`.

The public `master` tree is the maintained DS4.1 runtime. The default configuration
selects the qualified strict MTP/two-slot/exact-indexer profile. A fixed suite of
four freshly prefilled 64K contexts measured **17.0245 pooled decode tokens/s**
and **506.34 prefill tokens/s**, with every prefill above **503.01**. One request
was active at a time. The decode margin is narrow; see [benchmarks](benchmarks.md)
for the complete measurement and quality boundaries.

Four simultaneous **400,000-token conversations** are now also qualified with
MTP **off**, 2,048-token prefill chunks and eight retained checkpoint slots.
The continued run measured **10.264 aggregate decode tokens/s**, about **2.567
per stream**, restoring each conversation's own cache. Both phases completed
without swap or expert demand waits. This is a separate capacity configuration;
it does not extend the 64K MTP rate to four streams. [Full results](context400k-four-streams.md).

Implemented components include:

- Server-owned, resumable preparation from the official checkpoint and durable
  candidate artifacts.
- Native HTTP token serving, streamed greedy output, bounded request scheduling,
  continued KV state and in-memory prefix reuse.
- A compact resident expert baseline, best-current-version selection, asynchronous
  native upgrades and transaction-safe publication/retirement.
- Pinned inference owners, Linux-pressure feedback and severe-pressure recovery.
- Disk-backed Engram lookup with batched asynchronous reads and read-ahead.
- Observed-input expert sampling, idle candidate evaluation/requantization and
  publication/rollback. Candidate error improvement is a component metric.
- Bounded graph ownership, admitted target replay and synthetic correctness tests.

The baseline expert model and binary vocabulary path are approximate. Strict MTP
acceptance verifies the configured target; it does not establish equality with
full checkpoint execution. Binary history indexing and near-tie acceptance are
explicit experiments and are not the qualified defaults. [Configuration](configuration.md)
lists available choices; [design](design.md) explains the ownership policy.

The tree includes retained experimental diagnostics and historical performance
evidence; these are separate from the ordinary launch path. See
[archive access](archive/README.md) and [roadmap](roadmap.md). Use `scripts/serve.sh` and Ctrl-C, or the installed [manual user service](systemd.md).
Automatic startup is not enabled.
