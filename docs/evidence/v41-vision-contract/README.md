# V4.1 standalone vision qualification

The C++ contract is checkpoint-specific: 5120 language dimensions, 1024 total
image-block tokens, raster patches, three learned delimiters and raw BF16
weights. Static metadata validation inspects the GGUF header/ranges without a
backend or full weight reads. The exported actual artifact validated in 0.426 ms.

CPU checks passed: 109 plans/layouts against the official pure Python functions;
five complete RGB and BF16 patch comparisons against Pillow 13.0.0, including
400×50000 and 50000×400 inputs. The official requirements leave Pillow unpinned;
Pillow 13 changed bicubic pass ordering. The new V4.1 entrypoint explicitly uses
that ordering, while the original API preserves previous models' behavior.
Test Python is `/usr/bin/python` (NumPy 2.5.4); neither package is a runtime dependency.

From H(W+1)+2≤1024, HW≤1021 and the uncompressed patch count is at most
9HW≤9189. Backend guards conservatively allow 9216 patches and 3066 per axis.
Attention above 4096 patches uses independent two-head groups, retaining F32
attention/BF16 boundaries. CPU graph sizing (not HIP allocation) was 1,140,850,688
bytes at 4096 patches, 225,531,680 at 4097, and 884,736,000 at 9216. The inherited
2 GiB scratch guard remains unchanged.

Actual checkpoint standalone HIP execution used 39×39 patches, 169 projected
rows of width 5120, and no language model. Original handle 41746 exited normally
under GDB/shared flock. Weight load was 0.0963 s with 970,536,960 payload bytes
(warm filesystem/cache scope). All 43 exported stages were finite and exactly
BF16-valued. Observed encode with stage export was 2.98 s; a second complete
encode without export was 0.95 s. Scratch including retained Lt workspace was
457,191,936 bytes with diagnostic retention, 407,351,808 without; release_scratch
left the backend-owned 79,691,776-byte workspace, released on backend destruction.
These are single measurements, not sustained throughput or server latency.

Official `inference/vision.py`, actual checkpoint weights and the same patches
were run separately with Torch 2.13.0+git733fca1 / HIP 7.2.53211 and explicit
MATH SDPA (handle 64783, normal exit). Final embeddings NMSE was 1.302e-5 and
max absolute error 0.00390625; final normalized features NMSE 8.230e-5 and max
absolute error 0.002472. Patch embedding NMSE was 2.312e-10, with 99.9925% words
identical. Full per-stage values are in medium-reference.json. This is a finite,
close numerical comparison, **not bitexact parity or model-quality certification**.
The runtime's previously qualified source arithmetic and newer Torch reductions
need not make identical BF16 rounding decisions over 32 layers.

Reproduction sources: tests/runtime/check_ds41_vision_encoder.cpp and
 tests/test_ds41_vision_encoder_reference.py. Reference Python is
`llm-lab/envs/vllm/bin/python`, with existing MPI/ROCm compatibility libraries:
`llm-lab/builds/mpi-compat/install/lib`, `llm-lab/builds/rocm-compat/opt/rocm/lib`,
`/opt/rocm/lib`, and `.cache/ds41-sdk-attach-7.14/lib`. No packages were installed.
Runtime hashes before and after execution matched runtime-sha256.txt. Raw logs
and stages remain in `.cache/ds41-runs/v41-vision-encoder-qualification/`.

Maximum-boundary case (original handle 60036) also exited normally under
GDB/shared flock with the same before/after DSO hashes. A 3×3063 patch grid is
9189 patches and exactly 1024 image-block tokens (1021 embeddings + three
markers). Both full encodes completed; the first was 19.34 s and the second
18.59 s. Final features/embeddings were finite, BF16-valued and correctly shaped;
markers validated. Actual scratch including Lt workspace was 1,677,695,744 bytes,
below the unchanged 2 GiB cap. No max-grid PyTorch parity was measured. This
extreme-aspect stress case is not a typical image latency claim.

The CPU RGB differential was extended to seven cases, adding 1×65535 and
65535×1. Pillow 13 can round the contained image to zero width/height for such
sources; its pad is then entirely RGB127. The V4.1 path now preserves that
behavior rather than rejecting an otherwise valid image.
