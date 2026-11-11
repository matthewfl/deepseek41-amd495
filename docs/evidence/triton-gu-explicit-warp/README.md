# Explicit matrix-warp ownership: compile-only rejection

The installed Triton3.8 exposes Gluon RDNA3 WMMA and explicit
`AMDWMMALayout` warp bases. Its ordinary generated128×128 GU tile distributes
eight warps over two M groups and four N groups; production distributes
four M groups and two N groups. This raised a concrete register-lifetime
question: can the production-like ownership reduce the per-wave gate/up
operand footprint without giving up128-query weight reuse?

Before writing another Gluon kernel, one retained packet-decoder TTGIR module
was re-lowered through Triton's input-file compiler interface. The only source
change is its WMMA warp basis: `[[0,1],[0,2],[1,0]]` becomes
`[[1,0],[2,0],[0,1]]`. The arithmetic,128×128×64 tile, eight warps, one-stage
setting, packet decoder, BF16 boundaries and F32 accumulation remain specified
as before. Original blocked/shared encodings remain unchanged, so this does not
test a complete redesigned set of cooperative-load and shared-memory layouts.

The resulting compile has256 VGPRs,1192 private bytes/thread and401 VGPR spills,
versus932 private bytes and288 spills for the original packet128 compile.
The expected resource improvement does not occur. Compilation succeeds, but
no numerical or performance claim follows; the object was not launched.
No GPU job, model load or production mutation occurred.

This rejects changing only warp ownership as the next experiment. A further
compiler approach would need a different operand-distribution design with a
credible instruction/lifetime budget; access to explicit-layout APIs alone
does not supply it. No Gluon rewrite or additional tile sweep is queued from
this evidence. The1000TPS goal remains unmet; production stays569.632TPS.

The generator `bench/compile_triton_gu_warp_layout.py` checks exactly one
replacement and retains original/edited IR and code-object hashes. Its
resource receipt and independently verified source-delta receipt are adjacent.
