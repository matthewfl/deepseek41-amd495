# Shared disk prefix cache

The disk cache stores exact checkpoint state without repeatedly writing a whole
copy of the shared history for every conversation branch. It preserves the KV
precision used by the runtime; it does not quantize or approximate cached state.
Disk restoration is optional: a missing, incompatible or corrupt checkpoint is a
cache miss and the request can prefill normally.

## Finding a checkpoint

Each model layout and serving profile has a compressed token radix trie in RAM.
An edge contains a run of token IDs, so a common conversation head is represented
once in that index. A lookup walks the request's token path and chooses its
deepest eligible terminal. Scope restrictions still limit matches to explicitly
allowed boundaries. Different model identities and the full, 1-bit and 2-bit
serving profiles cannot restore one another's state.

The trie is rebuilt from verified manifests at startup. The manifests keep
the exact key tokens, not only a hash, and restoration checks those tokens again.
Token metadata is small compared with KV state; manifests currently retain their
own complete token keys rather than introducing another persistent parent chain.

## Sharing checkpoint bytes

Version 6 uses this layout:

```
<cache>/<layout fingerprint>/<profile-separated token hash>.dkv
<cache>/objects/blocks/<SHA-256 of bytes>.blk
```

A `.dkv` file is a small manifest: the existing identity and position header,
tensor names/types/shapes, exact token key, auxiliary replay metadata, references
to each tensor's blocks, and a checksum. Tensor bytes are divided independently
into fixed 256-KiB chunks; the final chunk can be shorter. Identical chunks share
the same immutable object, including unchanged KV history from a different
conversation branch. Mutable rolling state, feature tails and partial final
chunks simply receive different references when their bytes differ.

Every manifest lists all its own references. It does **not** say “restore the
parent and then apply these changes.” Expiring or evicting a parent
therefore cannot invalidate a surviving child. Reads verify each object's length
and SHA-256 before its bytes can be adopted as KV state.

## Ownership and disk work

The inference owner only consults the in-memory index, enqueues snapshots, and
marks entries expired or evicted. It never hashes tensor payloads, writes files,
collects blocks, samples filesystem space or waits for a disk writer. Restore
loads run on the server's existing reader worker. Initialization scans the cache
before requests are served.

A dedicated storage mutex serializes filesystem readers, publication and garbage
collection. It is never acquired while holding the in-memory index mutex.
Consequently a slow NVMe operation does not hold the mutex needed by prefix
probes, metrics or another optional save enqueue. The storage lock is independent
of the scheduler and inference locks.

Each new block is written to a unique temporary file, synchronized, and renamed.
The block directory is synchronized before the manifest is synchronized and
published with an atomic rename. A checkpoint becomes durable only after those
steps. The existing cache-directory lock excludes another process using the same
cache directory.

## Budget, expiry and recovery

Published-cache accounting charges each unique referenced block once, plus the
small manifest files. Sharing a large prefix therefore saves both physical space
and cache-budget charges. The host-memory queue has a separate bound that still
charges the complete pending snapshot; deduplication is not an excuse to retain
unbounded pinned host memory.

Before the worker has hashed a pending snapshot, the disk index reserves only its
estimated manifest size. Reserving its full logical payload would evict useful
shared ancestors before discovering that their KV blocks are already present.
After publication, the worker enforces the budget using the actual unique block
set. A new checkpoint that genuinely cannot fit may itself be evicted. An
unpublished transaction can temporarily consume extra space, bounded by an
admitted pending snapshot. Write failure leaves inference unaffected and causes
that optional persistence attempt to fail.

TTL and least-recently-used eviction retire manifests. Completing a response does
not prune its prompt ancestors: a following tool result or edit may branch before
the generated response ends, leaving the prompt as its deepest usable checkpoint.
Shared immutable blocks make retaining that checkpoint inexpensive. The
worker durably unlinks each retired manifest before releasing its block roots;
then it collects objects not referenced by any surviving manifest. A concurrent
restore holds the storage lock, so collection cannot remove a block halfway
through its read. Retired manifests waiting for unlink remain garbage-collection
roots even though they have left the lookup index.

Startup verifies manifest metadata/checksums, removes recognized incomplete
manifests, discards obsolete version-5 snapshots, and collects abandoned temporary
or unreferenced block objects. Cleanup is limited to cache-owned hexadecimal
layout/manifest names and recognized object names. Unrelated files are retained.
Block checksums are verified on restoration rather than rereading the entire KV
cache during startup. An externally removed or corrupted object causes a miss;
the invalid manifest is retired and its remaining unshared objects are collected.

## Regression coverage

The CPU tests cover randomized radix-trie insertion/removal against a reference
map; profile-separated lookup; native paged-KV round trips; actual sharing between
512- and 640-token native snapshots; branching manifests with eight logical blocks
stored in four physical objects; child restoration after ancestor expiry;
corruption, orphan recovery, TTL and queue backpressure; and a blocked real writer
that must not block index operations. These tests require no model or GPU work.

The ancestor regression reproduces the observed 8,326-token head, 86,427-token
prompt, 86,691-token completion and 96,463-token branched request. With all source
RAM checkpoints transferred to disk, the branch restores at token 86,427, including
after restart. Calling the former ancestor-pruning policy on the completion made
this test fail by deleting that prompt and falling back to token 8,326. The test
also checks shared block accounting and eventual TTL reclamation.
