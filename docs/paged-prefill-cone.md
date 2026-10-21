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

The synthetic GPU regression runs four layers over two 512-token chunks using
shared immutable random weights. With dense-flash attention and the generic Q8
GEMM path, it compares against canonical dense-flash
prefill and verifies 2,688 committed FFN rows instead of 4,096, byte-identical
retained raw/compressed/index/compressor state, matching counters and Engram
history, and exact continued-token logits. A second run stops at token 512,
checks its bounded state against a separate canonical reference, then resumes
the same cache to token 1,024 and checks the final state. The existing two-layer
executor regression also passes, including cancellation, import, page ownership
and checkpoint resume. Separate GPU journal tests accept suffix and zero-row
manifests and reject false counts or out-of-chunk intervals.

Under the full normal launch defaults, integrated qualification currently fails
byte equality in the late raw KV rings. The source KV, compressed, indexer and
compressor checks still pass. The difference isolates to the existing dense-Q8
GEMM dispatch boundary: 512-row tasks use Q8 weights with F16 activations, while
cropped 384/256-row tasks use a different activation-quantization path. Turning
off dense-Q8 for diagnosis makes the comparison exact, but the production
dispatch remains unchanged. Error quantification and a reference that accounts
for these precision boundaries are pending; normal-profile cone qualification
is incomplete.

These tests do not measure full-model throughput or compare discarded late
prefix HC values. The pruning fixture checks populated Engram token history;
it does not load an Engram table. Engram-bearing layers before the dependency
cutoff execute unchanged, and later Engram sources are explicitly rejected by
the existing causal-cone eligibility rule. Full-model concurrent performance
and continued-request acceptance still require measurement.
