# Packed attention projection scope

Source audit only; no implementation or admission change. Existing design is in `docs/four-stream-prefill-coordinator-design.md`, proposed packed attention boundary. The lower-memory serial-attention variant retains output-A low rank [8192,totalrows] F32, then runs one output-B. At4×2048 this costs256MiB retained low rank, versus1GiB for all full contexts. A projected [5120,totalrows] output is160MiB inside the shared phase arena until all member HC consumers finish. This is an additional lifetime requiring actual allocation proof, not automatic subtraction from existing attention scratch. At4×8192 low rank alone is1GiB.

The current prepare phase ends AFTER output-B and HCpost-attention/HCpre-FFN. Splitting it needs an earlier typed boundary, a shared projection graph, then per-member HC continuation, preserving Engram, compressor/index writes, counters, journal/version ownership and one stager generation. Existing output projection helper performs output-A group GEMMs followed by contiguous permutation [8192,rows] and output-B. It can be factored without altering attention semantics; packing does not reduce dot work.

Exact existing fresh-prefix131071/checkpoint0/chunk2048 causal plan has2652248 full layer rows per member. Output-B useful dots are2×8192×5120 per row, giving **1.697438720GF/prompt-token**,9.217% of18.4164493125 total. Earlier informal0.418GF/2.3% estimate incorrectly divided by four again and is withdrawn. Infinite output-B acceleration gives at most1.102× if time follows useful dots; doubling it gives about1.048×. These are arithmetic scenarios, not measured latency bounds: actual role time can differ. Measured dense category includes other projections and is not an output-B timing.

Useful projection budget (GF/prompt-token), from committed header-only shape/causal-plan receipt:

| Role | GF/token |
|---|---:|
| `attn_q_a` | 0.265224800 |
| `attn_q_b` | 1.697438720 |
| `attn_kv` | 0.111168960 |
| `attn_output_a` | 1.357950976 |
| `attn_output_b` | 1.697438720 |

Q/K/V packing can share weight conversion and improve GEMM geometry while retaining private per-member attention; it introduces packed Q lifetime up to1GiB at8192total rows, so attention tiling/last-use proof matters. Existing2048-row GEMMs may already be compute limited. Actual role-correlated timings are required before a several-hundred-line phase extension; no2× system gain is asserted.
