# Concurrent serving acceptance

To repeat the behavioral screen, use the normal manual launcher with
`server.concurrency = 2`, `server.context = 73728`, and `model.mtp = true`.
Current measured scope is recorded in [STATUS.md](STATUS.md); the longer commands
below are a repeatable procedure, not a claim of per-stream 64K MTP throughput.
Keep disk prefix caching off. The launcher supplies two in-memory checkpoint
slots, and adaptive dense prefill passes the normal launch capability checks.
No experimental environment override is needed. Require actual speculation with
`--require-speculation`. Vision, distributed execution and paged KV offload remain
outside this qualification.

Run these only when the GPU owner has completed the single-stream baseline.
Each command has a hard deadline, cancels both request processes on expiry,
and records complete response/conversation artifacts outside the repository.

```sh
python tools/qualify_concurrency.py --context-tokens 1024 --deadline 120 --require-speculation \
  --output ~/ds41-results/concurrent-smoke
python tools/qualify_concurrency.py --context-tokens 1024 --deadline 120 --require-speculation \
  --continue-from ~/ds41-results/concurrent-smoke \
  --output ~/ds41-results/concurrent-smoke-continued
python tools/qualify_concurrency.py --context-tokens 65536 --deadline 600 --require-speculation \
  --output ~/ds41-results/concurrent-64k
python tools/qualify_concurrency.py --context-tokens 65536 --deadline 600 --require-speculation \
  --continue-from ~/ds41-results/concurrent-64k \
  --output ~/ds41-results/concurrent-64k-continued
```

The smoke pair and its continuation check launch, transport and cache wiring
before spending minutes on long prompts. Both long cold requests have different private markers, sealed recall keys and run
nonces at the start of their content, so they must not accidentally reuse a
previous conversation. The server tokenizer sizes each prompt. Each response
must recall its own marker and omit the other conversation's marker. This is
a separately reported behavioral isolation and long-context recall screen, not a proof that every
KV element is correct or a general quantization-quality benchmark.

The client records distinct, stable response identities, complete SSE termination
and usage, finite public numerical
measurements, actual prompt/output counts and prompt accounting. It samples
`/metrics` to witness two admitted sequences. The cold pair can legitimately
contain prefill/decode overlap instead of two decoders: the first answer may
finish while the second long prompt is still being prefetched and computed.

The continuation pair appends the actual generated assistant turn and a new
user message to each saved transcript. It asks for the separate sealed recall
key, which was present only in the original prompt and must not have appeared
in the cold assistant answer. The suffix therefore cannot supply the answer
and hide a wrong-prefix restore. If the model revealed that key unasked, the
client reports a primed probe instead of claiming cached-context evidence.
Each must reuse at least its prior
prompt minus 256 tokens, compute no more than 1,024 new prompt tokens, and
return the correct sealed key and omit the other conversation's key. Metrics must witness two active
decoders on this short-suffix pair. Report cold prefill rates and cached
continuation rates separately; early EOS is valid for the marker task and
does not establish a fixed-length decode-throughput benchmark.

The API does not expose logits or exact physical KV copy counts. The native
fixture supplies separate evidence: two-slot gathered continuations have
finite, matching logits for identical cache inputs; bounded state restoration
covers raw KV, compressor/indexer state and Engram history; immutable prefix
pages survive bulk continuation and private tail forks. Actual API cache usage
is established by successful restore acknowledgments and token accounting.
Do not describe the behavioral screen as a complete numerical equivalence test.

Save the launch configuration, server log and build commit alongside the result
directories. A failed marker answer, missing concurrent decode witness,
request error, or insufficient prefix hit leaves that acceptance item open.
Do not tune around a failure before identifying whether it comes from model
quality, scheduling, cache ownership, or test timing. Very long uncached
suffixes after a restore remain a separate performance improvement.
