# Consecutive Engram read batching: source correction

Source-only audit; no build, GPU work or NVMe reads were performed.

`PagedEngramWorker::run` loops `runtime_->n_layers()`, which is the number of
Engram tables, **not** the40 transformer layers. Actual normal-model startup
in `decode17-normal-direct-q3-profile/gdb.log` reports:

```text
engram: layers=[1, 14] heads=8 key_len=256 max_ngram=4
rows=[384006168, 384016682], 2 table(s) embedded in the GGUF (not mapped)
```

The current consecutive cohort path therefore makes **two** serial
`read_layer` calls for the entire q2–q5 forward. Its maintained gathered-upload
fixture explicitly asserts `completed_read_calls()==2`; mixed-slot fallback
retains per-lane calls (q3 example asserts6).

Serial waiting is real: `read_layer` hashes/extracts its table's rows and calls
`DeepSeek4EngramTable::read`, which calls `ReadOnlyFile::read_batch` with the
shared admitted scratch. That method registers one descriptor, submits rows,
waits until the whole batch completes, then unregisters the descriptor before
returning. The worker then starts its second table. It does not currently queue
both tables together, but this is2 round trips, not80.

`ReadOnlyFile::read_batch` currently accepts one descriptor per batch.
Cross-table submission would require a proven common-file descriptor or a
bounded multi-file extension, plus additional admitted per-table request/raw
row scratch. Existing scratch reuses one table's rows and one registered DMA
buffer ring. All history updates currently occur only after both reads succeed
in the consecutive path, which any later implementation must preserve.

The previous~6.16ms consumer-wait observation predates consecutive q-batch
reads and cannot establish the current two-batch latency or a5ms saving.
Cross-table batching could at most overlap those two existing batches; it
cannot remove39/40 serial layer waits because those waits do not exist.
No implementation is justified until a fresh post-splitKV/post-Engram-batch
profile measures current worker read time and exposed consumer wait. Any later
NVMe fixture should compare the same finite synthetic rows/layout and real
failure/cancellation behavior under bounded pinned admission, outside a live
model qualification run.
