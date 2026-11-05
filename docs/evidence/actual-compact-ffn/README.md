# Actual-roster compact GU/down control

One baseline/candidate, no production edits. Actual captured layer8/position2048 input/routes/formats/maps/descriptors, T8192/r6/E384/D5120/I2304. All formats compact16. Weights are the three extracted prepared-GGUF layer8 IQ2_XXS/IQ2_XXS/Q2_K tensors (3,822,059,520bytes), **baseline control, NOT authenticated captured runtime payloads**. Extraction receipt and SHA256 verification required; no full BF16 expansion or fabricated route counts. CPU first8sampledrows/tensor dequantization→BF16 checks pass40,960gate+40,960up+18,432down words exactly.

Baseline uses current GU bigBM128/BN128+smallBM64/BN64, Q2 down big/smallBM128, actual routing combine with zero shared base. Candidate substitutes only the existing BM64/BN256 GU for48expertsQ>=256; original big65..255 and small unchanged. Separate padded expert-contiguous input offsets retain original output/source order;40,192paddedrows=411,566,080bytes(392.5MiB), invalid padded rows zero. Every primary candidate timing includes gathering. No inflated Q or changes to precision/quantization/accumulator order.

GDB24277 normal exit:113,246,208BF16 hidden words and41,943,040final F32 words bitexact between candidate/baseline; final/routed finite. Current code-object candidate256VGPR versus baselinebig253; both LDS55,296bytes/local0/1activeblockCU, candidate private/spills0 and actual scratchinstructions0. Named8packet/SHORT_A policy retained, no new geometry variant.

Four warm rotating paired rounds, HIP events:

|Component|Baseline median|Candidate median|Ratio|
|---|---:|---:|---:|
|GU including candidate gather|147.692ms|139.360ms|1.0598x|
|Routed GU+down+combine|242.963ms|233.885ms|1.0388x|

Mean whole ratio1.0308x; full per-round numbers retained because variation is material (one candidate whole round245.684ms). Down alone86.838ms. This is a modest component gain, not a demonstrated production improvement or enough to reach the serving target. Shared dense FFN/router/attention/Engram are excluded; “whole” means the routed path only. Actual valid-route useful GU2.319282TF implies approximately15.70TF/s at baseline GU median; issued-fragment arithmetic is4.785%higher. Do not compare whole-path dot throughput with raw instruction issue as equivalent workloads.

Explicit logical retained data allocations5,887,135,496bytes; add4-byte finite counter and largest temporary spotdecode allocation81,952bytes gives5,887,217,452bytes. This is a diagnostic data-owner sum, **not physical allocation/provider admission**, and excludes runtime/module/library bookkeeping. Eight-MiB CPU upload buffer streams weights; host reference copies retain full hidden/final output but no expanded full weights. No serving capacity/reserve is modified.

Artifacts `~/.cache/ds41-runs/actual-compact-ffn`; source14ddc55, compile49216. Source/weight/snapshot hashes validated and fixture resources inspected before GPU. Reproduce prepare_actual_compact_ffn.py with --build/--output/--snapshot/--weights and --compile; separately coordinate GDB under shared flock using plan.json gpu_run. Wrapper has no automatic GPU execution. Payload hashing now also occurs under the same exclusive lock before compilation. No further candidate/tuning runs queued.
