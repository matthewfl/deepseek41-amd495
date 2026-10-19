# Explicit external compact-base experiment

This is an opt-in performance/quality experiment using the already downloaded
Lucebox IM1017 uniform signed FP2S experts. It does not claim that the release
passes the adaptive runtime's local quality gate. All imported records and model
metrics report `quality_approved=false`; normal serving defaults remain native.
Main dense/attention/Engram storage and activation contracts are unchanged.

The full main expert base is158.20GiB. Mapped payloads consume physical RAM and
are charged to the expert budget even though Torch's CUDA allocator does not
report their weight bytes. They do not constitute extra GPU memory. An expert
has three independently owned mappings so eviction can reclaim an individual
expert. Current final mapping release synchronizes the GPU before unregistering;
this conservative implementation needs eviction-latency measurement.

## Preparation

From `/home/llm-server/ds41-adaptive-runtime`, run manually:

```sh
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 1800 \
  scripts/native-python.sh experiments/prepare_external_base.py
```

This reads canonical expert and compact release payloads, validates checksums and
wire geometry, and writes small immutable provenance records plus a checksummed
complete manifest under `cache/external-base`. It neither duplicates the GGUF nor
runs inference. Progress is in `records/external-base-preparation.{json,log}` when
stdout is redirected to that log. Preparation may exceed ten minutes; inference
benchmarks remain capped at600seconds. A partial import cannot pass the full
manifest count/uniqueness checks.

The native source identity is a **whole-expert** SHA over native projections and
scales. Cached expert parts expose that same expert-scoped hash; a standalone
canonical gate-tensor SHA is different and must not replace it.

## Candidate benchmark

```sh
CPATH=/home/llm-server/llm-lab/src/ds41-review/rocWMMA/library/include \
flock -n /home/llm-server/llm-lab/run/suite.lock timeout 3600 \
  scripts/native-python.sh experiments/benchmark_bulk_initial_prefill.py \
  --tokens 1024 --decode 4 --expert-gib 136 \
  --indexer-workspace-mib 2048 --dense-chunk-rows 2048 --routed-wmma \
  --experimental-external-base \
  /home/llm-server/llm-lab/models/Lucebox-DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
  --warm-fixed-base --report records/external-initial-1024.json
```

The outer deadline includes startup preparation and mapping. The driver starts a
separate600-second inference deadline after verification/warming. Startup reads
reverify whole native expert identities in the current process. The model changes
its entire base assignment atomically in one precision epoch; failed verification
or stale expected versions cannot partially publish it. Existing snapshots remain
immutable. Weight warming is allowed; prompt/KV reuse is absent.

Fixed warming distributes a resident subset across all40layers and reserves one
full compact layer's payload capacity for cold streaming. Soft preferences avoid
an LRU scan evicting all warm experts. They are not hard pins: pressure may evict
them. Counts and charged bytes are recorded. This first experiment does not enable
MTP, idle refinement or automatic native promotions; those remain separate
integration/acceptance work. It does not establish the full adaptive plan.

After the small smoke test, measure actual64K prefill/decode with the same explicit
precision configuration and record physical-memory peaks. Small-context rates are
not extrapolated to64K. The current target remains≥500prefill TPS and≥10strict
decode TPS at64K, followed by HTTP, MTP, pressure/concurrency and quality checks.
No full-base or64K result exists yet for this adapter.

Per-layer candidate telemetry includes Linux memory/locked-page counters, process
RSS/pin counters, DRM GTT/VRAM usage and Torch allocation peaks. Pool statistics
separately charge host-mapped payload bytes. Routed acquisition/descriptor/
dispatch timings are **host wall time**, including blocking IO/validation; they
are not GPU kernel durations and need not sum to whole-model inference time.

### Bounded attention and reliable inference deadlines

The next candidate adds `--attention-prefill-chunk-rows 2048`. Full QR/KV/index
updates keep their logical batch; independent query/attention/output-projection
work uses bounded rows. `--smoke-attention-compare` with `--smoke-tokens 128`
compares whole versus64-row chunked attention for two teacher-forced positions
before resetting KV. A provisional0.02TVscreen stops a large regression; passing
it does not certify model quality or imported expert quantization.

Inference deadlines now also have an external Linux pidfd watchdog. It can send
SIGTERM at600s even when Python is blocked in native code, thenSIGKILL after10s
if required. Its separate `*-deadline.json` records a hard timeout. Normal exit
or explicit cancellation stops the watchdog; pidfds prevent signaling a reused
PID. Startup verification/warming retains its separate outer deadline.

### Guarded source-verification reuse

Future cold verification captures every source shard's checked safetensors header,
path/device/inode/size/mtime/ctime before and after verifying all expert payload
hashes. It writes a local proof only when both states match. A matching proof
can restore those already-verified hashes on subsequent starts. It is tied to the
entire imported artifact manifest; it does not infer hashes from file metadata,
certify quantization quality, or authenticate against an adversarial local writer.
Checkpoint files must remain immutable during serving. `--reverify-source`
forces full reads; missing/corrupt/stale proofs fall back to fresh readers/caches.
The running trial that first exposed the memory stall predates this optimization.

The current retry lowers expert capacity to128GiBand uses
`--routed-chunk-rows 32768 --attention-prefill-chunk-rows 2048
--smoke-attention-compare --smoke-tokens 128`. Retiring consumed FFN phase tensors
halves the measured32K/top6submodel peak. Larger routed batches reduce padding
waste while bounded attention removes its full-query/output peak. Exact numerical
and memory submodel checks are recorded; this configuration has no completed64K
result yet. Use `timeout --kill-after=15 3600` as the outer startup/cleanup limit.
