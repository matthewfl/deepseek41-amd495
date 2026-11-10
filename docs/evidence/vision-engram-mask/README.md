# V4.1 image Engram residual exclusion

Official `inference/model.py` masks the Engram gate to zero on image rows.
Dead n-gram history prevents text n-grams crossing images, but does not close
that residual gate. Both behaviors are required.

The shared apply graph now accepts an optional F32 text mask, broadcasting
`[1, 1, tokens]` over HC copies. Host and device-residual runners populate it
from request-owned image spans and absolute token positions. Text-only chunks
retain the original graph. The bounded mask upload uses 32 KiB stack storage;
its graph tensor is allocated by the existing admitted/borrowed arena. The
image prefill sizing definition includes this tensor and upload bytes.

CPU numerical test `tests/runtime/check_engram_image_mask.cpp` executes the
actual GGML apply graph and both runner paths on the CPU backend. It verifies
image residual identity and bit-identical text results against unmasked apply,
including F32/BF16 affine storage, an entirely masked chunk, multiple images,
chunk boundaries and a nonzero absolute position. The runner's existing
64-node metadata allocation is exercised. Test passes with one CPU thread.
No GPU execution or main build tree mutation was performed.
