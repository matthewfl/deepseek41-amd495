# Paged cold-prefill dependency pruning

The adaptive paged stager now intersects each layer task with the same causal
dependency cone used by serial layer-major prefill. It retains the original
chunk residual allocation and numerical row coordinates. Early chunks can skip
late layers entirely; a chunk crossing a retained suffix executes only that
suffix, with matching residual and staggered-HC coefficient offsets. Attention
uses the same explicit raw-window floor, restored when the task ends. Eligible
KV-source prefix bands retain their KV writes while omitting unused FFN work.
There is no additional whole-prompt residual allocation.

An interior checkpoint is an exact endpoint for the first segment. After its
bounded state is saved, the same staging cache continues toward the final
endpoint. Normal terminal checkpoint capture still uses the existing final
prompt-row gather. No expert precision roster is attached to a sequence.

Learning journals record actual work. A per-layer device manifest specifies the
absolute start and number of executed FFN rows. Skipped layers and KV-only
bands publish zero FFN rows; cropped layers publish their actual interval.
Validation checks each interval, request identity, publication epoch and sampled
position before any committed journal changes. The existing full-chunk commit
API remains available unchanged.

The synthetic GPU regression uses shared immutable random weights. Its small
geometry runs four layers over two 512-token chunks and verifies 2,688
committed FFN rows instead of 4,096. Source raw rings, every compressed/indexer
and compressor payload, counters and Engram history must remain byte-identical.
The fixture also checks an interior checkpoint and resumes the same cache to
the final boundary.

The normal dense-Q8 GEMM dispatch changes activation representation at 512
rows: larger tasks use F16 activations, while cropped 384/256-row tasks use the
existing integer-activation path. Exact equality across that boundary is not a
valid arithmetic invariant. Only the small geometry's late raw rings and
continued logits receive a component error budget: NMSE at most `2e-4`
(relative RMS error about 1.4%) **and** maximum absolute error at most 2% of the
reference peak magnitude. Nonfinite values, shape changes and errors against
an all-zero reference fail. Both limits apply; a low average error cannot hide
an excessive peak. This is an explicit Q8 activation-error budget for the
bounded probe, consistent with the existing quantized-operator checks; it is
not a full-model quality threshold or a guarantee over arbitrary inputs.

An independent large geometry uses 2,048 tokens and a 256-token raw window.
Its cropped tasks retain at least 512 rows, preserving the same activation
representation. All bounded state and continued logits must remain exact in
that case, including checkpoint-and-resume. The test therefore separates cone
and ownership correctness from the known activation-precision boundary without
changing production dispatch or requiring a slower kernel for bitwise results.

The observed small probe had late raw-ring NMSE `2.878e-5` and `6.558e-5`, with
maximum errors 0.0234 and 0.0382 against reference peaks 4.39 and 4.02.
Continued-logit NMSE was `7.174e-5`, with maximum error 0.02485 against a peak of
2.708. The large matching-precision geometry passed exact comparison. These
are random-weight component measurements, not model-quality scores.

The existing two-layer executor regression covers cancellation, import, page
ownership and checkpoint resume. Separate GPU journal tests accept suffix and
zero-row manifests and reject false counts or out-of-chunk intervals.

These tests do not measure full-model throughput or compare discarded late
prefix HC values. The pruning fixture checks populated Engram token history;
it does not load an Engram table. Engram-bearing layers before the dependency
cutoff execute unchanged, and later Engram sources are explicitly rejected by
the existing causal-cone eligibility rule. Quality of the full 40-layer model,
concurrent performance and continued-request acceptance require separate
measurement; passing this component budget does not establish those results.
