# Local paged Engram dependency telemetry

Normal adaptive q3 uses deepseek4_paged_gathered_step, not the older cluster-only Ds4EngramAsync path in deepseek4_fused_verify.inc. In deepseek4_graph.cpp the normal path sets pinned_upload from adaptive_runtime, starts PagedEngramWorker before position/page-map/hash uploads, and joins it at the key-upload consumer boundary. It already overlaps CPU disk/hash/decode work with metadata preparation. The fallback without adaptive pinned uploads performs synchronous per-lane reads.

The worker snapshots token history and retains admitted output/read scratch. Consecutive q1–5 rows make two read_layer calls, one per actual Engram table (transformer layers1 and14), with all tokens batched per table. It sorts/deduplicates requested rows inside each table. Only complete successful reads publish the chronological history; early exits drain without publishing. No new worker, callback, graph invalidation or asynchronous state policy is introduced here.

For this model,24 hashed rows/token/table and264 encoded bytes/row give an upper logical file-request payload of48*q*264bytes before dedup:12672bytes atq1,38016bytes atq3. Decoded upload is48*q*256*4=49152*qbytes. These are not physical NVMe transfer counts: the file is opened buffered, cache hits and page amplification vary, and the existing row counter counts logical rows before dedup. CPU trace range byte metadata similarly describes decoded payload, not actual storage traffic.

## Telemetry correction

PagedEngramWorker already measures READ as worker duration (hashing, two read batches, decoding and scheduling), and WAIT as time blocked at the later consumer join. READ includes overlapped work and must never be treated as an additive uncovered dependency. full_graph_set includes metadata/input preparation, key upload and the consumer WAIT.

The paged DSpark target bridge previously passed null telemetry to gathered_step, so its normal verifier work was absent from the shared request's detailed timing accumulator. The new optional pointer follows the existing timing opt-in through DSparkTargetOperations, the paged bridge and synchronous target round. Each verify uses a fresh zero-initialized invocation record and merges it once into the request accumulator. The adapter clears the pointer before retirement; rounds retain no telemetry pointer after synchronous verify. Failed returns also merge their completed partial measurements once.

The existing telemetry merge helper is reused by the paged bridge and includes engram_wait_us. Existing timing output now appends engram_wait and full_set_ex_wait (saturating full_set-minus-wait) alongside the unchanged engram_read field. The latter residual still includes uploads and bookkeeping; it is not pure CPU arithmetic time. No new profiler callback or per-kernel atomic is added, so HIP replay qualification is unaffected.

The maintained paged target GPU fixture now passes a real counter sink, requires nonzero compute timing on a successful round, and verifies cancellation does not recount the completed input/read/wait work. This source leaf was prepared without a CPU/GPU build while a normal model run was live; the coordinated native build and fixture run remain required. The next normal qualification can establish actual mean exposed Engram WAIT before any further I/O-overlap implementation is proposed.
