# LDS-only ring fence lowering audit

CPU compilation only. No production protocol edit, GPU execution, timing claim or correctness approval. `probe.hip` has no launcher. Its final two kernels are deliberately instruction-lowering controls, not executable synchronization tests (counter initialization/complete protocol intentionally absent).

## Primary contract and installed toolchain

The [LLVM AMDGPU fence/address-space rules](https://llvm.org/docs/AMDGPUUsage.html#fence-and-address-spaces) explain that an unqualified fence conservatively orders additional address spaces. Local-only relaxation annotations permit less synchronization; optimizers may discard annotations and become more conservative. The [Clang builtin contract](https://clang.llvm.org/docs/LanguageExtensions.html#builtin-amdgcn-fence) accepts ordering, synchronization scope and optional local/global address-space names. The [LLVM fence semantics](https://llvm.org/docs/LangRef.html#fence-instruction) provide the fence/atomic synchronization argument used below. This audit relies on the AMDGPU target extension, not a portable C++ replacement for interthread barriers.

Installed `/opt/rocm/llvm/bin/clang`: AMD clang22.0.0git, revision `f58b06dce1f9c15707c5f808fd002e18c2accf7e`. Compile flags and reproduction are in `compile.sh`; `hashes.txt` pins compiler/source/IR/ISA, `receipt.json` pins primary-page contents and actual ring-source/header inputs. No GPU runtime is initialized. Both optimized LLVM IR and gfx1151 assembly retained.

## Measured compiler behavior

Local pattern:

```cpp
__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
__hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELAXED, 3);
// On an observing path, after its relaxed load/RMW:
__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
```

IR retains monotonic WG atomics in address-space3 and WG release/acquire fences annotated `amdgpu-synchronize-as=local`. Kernel-body comparison avoids function-call ABI prologue/epilogue waits:

|Control|gl0 invalidations|VMEM wait instructions|LDS wait instructions|VGPR|LDS|Private|
|---|---:|---:|---:|---:|---:|---:|
|HIP release/acquire/acq_rel|2|2|6|7|1028B|0|
|Relaxed WG DS + explicit local fences|0|1|4|7|1028B|0|

The local control's sole VMEM wait moves to actual use of its unrelated global-load value near output. Old control waits before arrival and again at acquire, and invalidates gl0 after acquire operations. LDS completion waits remain: this is not fence deletion. Inspect exact counts in `receipt.json` if compiler regeneration changes lowering. Standalone noinline device helper entries also contain conservative device-call ABI waits; those are not handshake costs and must not be confused with kernel-body evidence. Atomic combining in this miniature is not representative of the real leader-only protocol.

## Proposed protocol proof obligations — not yet implemented

All counters and transferred payload are LDS, same CTA/WGP allocation; scope remains workgroup. Do not substitute `wavefront` scope for cross-wave synchronization. Initialization retains the existing common CTA barrier. Counts remain monotone, no generation reset/overflow during a dispatch. A slot cannot be reused before all eight consumers retire its previous generation. All read paths must establish ordering even when the FIRST poll already meets its target.

1. **Producer write → arrival.** Every participating producer lane completes its payload LDS stores and executes local RELEASE before wave-leader relaxed arrival RMW. Preserve explicit wave convergence and the existing wave-issued LDS completion drain; do not turn this into a leader-only fence. The wave leader represents its whole wave only under the target's verified converged wave32 execution/ISA ordering, not by portable C++ thread inference.
2. **Arrival chain → ready.** Aggregator leader polls arrival relaxed until the final expected value, then executes local ACQUIRE unconditionally on success. Its observation of the terminal RMW sequence joins the producers' release-fence publications. It then executes local RELEASE before relaxed ready-store. All arrival increments must remain RMWs on the same counter; a plain reset/store inside the generation chain invalidates this argument. Observing only one producer's private flag would not collect all producers.
3. **Ready → consumer read.** Wave leader polls ready relaxed and broadcasts success/abort status. After broadcast and convergence, **ALL participating consumer lanes execute local ACQUIRE before any payload LDS load**. Shuffle broadcasts a scalar result; it is not a memory fence. Fence placement cannot be only inside the poll loop or leader branch. This includes success on the initial poll. Inactive column consumer waves still participate in retirement exactly as the existing protocol requires.
4. **Read → retirement.** ALL consumer lanes finish their LDS reads and execute local RELEASE, preserving wave-issued LDS completion/convergence, before leader relaxed retirement RMW. Producer polling terminal retirement executes local ACQUIRE on every producer lane after leader-status broadcast and before overwriting/reusing the slot. Thus the reuse chain protects previous reads, not merely publication of new writes.

The abstract fence/RMW sequence gives inter-wave transitivity after wave leaders correctly summarize and broadcast lane work. It does not by itself prove that leader-only control gathers all lane operations. That target-specific wave32 premise must be verified in actual optimized full-kernel ISA plus the independent integer protocol fixtures with delayed producers/consumers, tails, replay and abort. Do not rely on instruction lockstep alone while allowing compiler motion across a shuffle. Retain compiler-visible local fences on all lanes and explicit wave convergence; review execution masks and emitted LDS waits before adoption. No new CTA-wide barrier should be inserted into the role-asymmetric loop (would deadlock independent producer/consumer progress).

## Why this does not publish global memory

Only LDS payload bytes are passed between producer/consumer roles. Global weight/source loads feed registers, then explicit LDS stores; no consumer relies on another role's global store, global atomic result, or scalar-cache mutation. Unrelated global prefetches may therefore remain outstanding across the local handshake, subject to their own value dependencies before LDS writes. Final per-thread global output/status writes are consumed after kernel/host completion, not made visible to another in-flight role by ready/retired.

Existing global error-report atomics remain global operations; local abort is only an LDS cancellation signal. If any diagnostic or future path requires consumers to observe corresponding global error/payload bytes during the kernel, that path must retain appropriate global synchronization. Source audit covers the pinned ring versions listed in `receipt.json`, not all possible callers. WMMA consuming already-loaded registers does not require shared slot storage to remain live beyond the last LDS read; actual full code must still demonstrate those reads complete before retirement.

**Recommendation:** the compiler result supports a narrowly scoped local-fence candidate if ATT confirms these global drains are material. It does not authorize replacing the protocol yet. First requalify the complete independent integer fixtures and exact full-FFN outputs under the actual all-lanes protocol; no performance claim follows from this compile-only evidence.
