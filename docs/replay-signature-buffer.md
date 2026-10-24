# Bounded exact replay-signature buffering

The byte stream and all fields of the existing replay serializer are unchanged. Its comparison sink now accumulates at most 2 KiB on the stack while any exact candidate remains, then compares that chunk with the existing signatures. A final partial flush is required before selecting a hit. When all candidates mismatch, every remaining metadata field, source-membership check, and size limit is still evaluated; the sink only counts bytes rather than copying them. No graph metadata is trusted without validation. Quotas, lifetime rules, signature format and replay policy are unchanged.

## CPU construction and matching screen

```
c++ -O3 -std=c++17 -Iruntime/deps/llama.cpp/ggml/src/ggml-cuda tests/runtime/screen_replay_signature_cpu.cpp -o /tmp/screen-replay-signature
/tmp/screen-replay-signature
```

The model-free screen builds synthetic 5,000/7,000-node metadata descriptors with the production varint and reversible 64-byte block encoding helpers. It measures serialization construction plus six-slot matching. It does not measure graph traversal/hash-membership admission, arena sizing, actual graph submission or GPU runtime. The full serialized stream is the independent byte oracle; random chunk boundaries, mutations, shorter/longer entries, duplicate matches and sink failures compare against the original matcher. Timing modes rotate over 31 repetitions to reduce order bias. Mode 0 is original comparison, 1 active-candidate bitmask (rejected), 2 always buffered (miss regression), 3 the selected mixed sink.

| Nodes | Case | Original ms | Mixed ms | Comparison calls before/after |
|---|---|---:|---:|---:|
| 5,000 | Hit | .904601 | .599070 | 135,000 / 186 |
| 5,000 | Miss | .466060 | .320630 | 135,000 / 1 |
| 7,000 | Hit | 1.274841 | .844891 | 189,000 / 260 |
| 7,000 | Miss | .667520 | .447170 | 189,000 / 1 |

This supports about .3–.43 ms of host work reduction for one large synthetic hit. The real prefix is much smaller than its suffix; two large-graph savings must not be assumed. No serving TPS or critical-path improvement is claimed.

## Actual maintained GPU fixture

An isolated backend translation unit and fixture were compiled from this worktree using the current root native build compile/link commands, retaining all other native objects read-only. The compile and GDB run held `/home/llm-server/.cache/ds41-gpu.lock`. The unchanged maintained `check_eager_replay.cu` passed and GDB returned 0 with normal exit (PID 1863386): six live variants and seventh LRU, metadata pressure, overaggregate exact fallback, changed uploads, TLS policy mismatch, range/arena lifetime, missing proof/arena fallback, and compact/native pointer/codec transitions with bitwise exact outputs/journals for q1–5.

The CPU screen isolates signature construction/matching. The GPU fixture verifies integration correctness; it is not a signature-only timer or a serving throughput measurement. Raw outputs are in `docs/evidence/replay-signature-buffer/`.
