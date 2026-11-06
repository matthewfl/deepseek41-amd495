# Independent default-off aligned CONT/copy service control

Build58940 terminal0, complete GDB/SDK/wholegraph ABBA91630 terminal0; all locks released. Private onecpy.cu TU, no backend/model build or production CPY switch. MacroDS41_CPY_VECTOR_COPY_CONTROL plus environmentDS41_CPY_VECTOR_COPY required. Same gfx1151 and cached same-device normalCUDA-buft owner scope as concat; same-type contiguous extents>=1MiB, pointers/bytes16B aligned, disjoint spans. Identical or partially overlapping ranges, foreign/unknown ownership, conversions and strided layouts retain the original path. No allocation/pointer query/precision change. Shared generic helper deliberately not introduced before this independent gate.

## Isolated actual GGML CONT, source shape65536×2048F32 (512MiB)

| Backing | Baseline synchronized median | uint4 copy median | Observed service |
|---|---:|---:|---|
| Actual provider/native | 4.98920ms | 4.66184ms | old one copy API+copyBuffer, new one bytecopy kernel |
| Lockedmapped normal CUDA owner | 20.03610ms | 4.67161ms | old one ~20ms copy API/no copy kernel, new one ~4.55ms bytecopy kernel |

Three matched instrumented windows per process after warmup, not a sustained roof or ABBA claim for this isolated row. API+kernel+marker CSVs retained. Matched backing scope is identical to previous concat controls: mapped owner physically hipHostMallocNonCoherent+locked under normalCUDA allocation policy, explicit conservative same-bank ticket; native uses actual mandatory provider. Both buftROCm0; pointer attributes retained. Neither establishes full server arena placement.

Kernel10VGPR/14SGPR/0LDS/0private/0spills; global128-bit load/store, no floating arithmetic. Full rawbyte destination and source-immutability checks pass for F32/F16/BF16/I32/I8, belowfloor, unalignedsize, shiftedview/canary, noncontiguous, sameaddress and unchanged F32→BF16 conversion path. All physical charges including opaque allowance refunded. Candidate complete CONT graph captured/replayed three times bitexact bothbackings.

## Reused actual scorer/top_k complete graph

Unchanged finalFFNagent fixture/binary (source/executablehashes recorded) uses actual F32query indexer<true,true,false>,32heads/128headwidth,65536keys×2048queries, CONT→top_k512, plus retainedsource and extra sum_rows consumer. No duplicate scorer harness or scoring math changes. Both native/mapped and small edge/mapped variants preserve complete I32selection, all134,217,728score words, extra consumer and capture/replay checks. Ties/NaNs/infinities/signedzeros covered by fixture's independent small inputs. This qualifies replacing copy service, not removing CONT/aliasing its output.

Four independent GDB processes in baseline,candidate,candidate,baseline order. Each contains its existing alternating CONT/direct measurements. Wholegraph includes scorer+top_k+extraSUM; sourcevalidation/readbacks outside timing. See summary.json for every row and pooled results. Mapped CONT baseline runmedians122.529/122.051ms versus candidate104.422/106.733ms; directcontrol~100–103ms. Native CONT106.070/106.233ms versus105.022/106.781ms—small/noisy wholegraph difference, do not overclaim. Candidate mapped CONT approaches native; direct no-copy remains another~4ms lower. No full-model speed, DDR bandwidth or thermal causality claim.

## Next decision

Keep this control default-off pending parent review. Production reuse should factor one private bytecopy helper with joined/nonjoined specializations, cachedgfx/owner/size/alignment/overlap checks and existing fallbacks, without adding experimental servingflags. However parent separately evaluates deleting redundant scorer CONT entirely; do not conflate that graph/lifetime optimization with this service-path substitution. Other prepare/finish copies may benefit, but no source-independent whole-run saving is claimed from this512MiB control.

## Serving disposition after copy elimination

The default-off control has been removed from serving source and preserved as
`private-control-not-applied.patch`. The exact1MiB follow-up regressed, so the
positive512MiB test cannot justify that universal floor. More importantly, the
current serving graph now removes both the large scorer CONT and fresh HC
collapse CONT outright. No remaining current contiguous CPY/CONT at the tested
large size has been source-qualified; larger backend_tensor_copy boundaries
bypass this GGML helper. Generic CPY specialization is therefore deferred,
including the proposed shared-helper cleanup. The separately qualified CONCAT
specialization stays enabled and unchanged. No CPY gain is included in the next
full-server forecast. Reproducing the private control from this checkout requires
applying the preserved patch in an isolated worktree before using the recorded
macro/env and compile flags; it is intentionally absent from normal builds.
