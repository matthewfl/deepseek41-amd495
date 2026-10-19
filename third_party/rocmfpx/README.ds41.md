# Standalone ROCmFPx codec snapshot

The C implementation is copied verbatim from the existing local Lucebox source.
See PROVENANCE.json for content hashes and the source location, and LICENSE for
the retained MIT notice. The header's ggml.h include is replaced with a minimal
portability header; no ggml model execution or GPU backend is linked.

The DS41 wrapper uses the existing MIX two-codebook fitter with sorted books
[-1,0,1,2] and [-2,-1,0,1]. For the second book it reverses each two-bit index
so the result uses the existing ROCMFP2S signed-half-scale decoder layout.
The fitter searches only five UE4M3 scale candidates around max_abs/2. It is
not globally optimal, even on the small validation fixture. Optional importance
weights are per input feature. No ROCMFP2_AFFINE compile definition is used.

The snapshot also contains upstream FP3/6/8 functions to preserve source integrity;
they are not enabled as DS41 representations by this integration.
