# Clean gfx1151 CONCAT integration gate

Serving source specialization has **no experiment macro/environment gate**. HIP-only, exact cached CC `GGML_CUDA_CC_OFFSET_AMD+0x1151`, total>=1MiB, contiguous source+destination, dim1/ne2=ne3=1, ne1<=65535, all pointers and both input extents16B-aligned. No allocation, pointer query, stream or tensor layout change. All other paths retain existing dispatch. Previous private macro control is preserved in `private-control.patch`, not dead serving flags. Parent still owns integration/build; this branch did not edit main or run a full model.

One private concat TU and minimal host fixtures rebuilt against frozen ring-spans GGML DSOs; build39700 terminal0. Resource14VGPR/20SGPR/0LDS/0private/0spills; same uint4 kernel body. Capture/ABBA/typed96195 terminal0, mixed actual-stager smoke13282 terminal0. All locks released.

| Full matched chain | Baseline pooled ms | Clean candidate pooled ms | Speedup |
|---|---:|---:|---:|
| Native actual provider | 5.0008745 | 4.761515 | 1.05027× |
| Lockedmapped explicit bank owner | 18.2959495 | 4.9272095 | 3.71325× |

Four synchronized5-repeat processes per backing in ABBA order. No model/sustained throughput claim. Exactly3uint4 launches and zero copy APIs in each candidate target; complete41,943,040-element output bitwise oracle and physical refunds pass. Entire graph capture+3replays bitwise both owners. SDK7.14/runtime/library paths same as prior receipt; hashes and exact plans retained.

Typed eligible tests use D1024×(512+1024) so F32/I32=6MiB, F16/BF16=3MiB, I8=1.5MiB. Actual kernel trace proves exactly5eligible GPU launches; all bytewise CPU oracles pass. Existing unaligned boundary, shiftedview/canary, dim0, ne1=70000 and noncontiguous fallback tests remain exact OFF/ON. Tiny old helper cases are not claimed eligible after floor introduction.

One actual four-member, ratio2, two-native-hot stager rerun uses the clean DSO with no experiment environment. Full179,138,344B state file byte-compared against prior OFF baseline, SHA110013d16db7c171b67bf301d6508a135b58eef336102d8c8139ba9ee32cc7d9. Entire per-request journal assertions/committed route+native counters/cancellation/reset checks pass. Complete provider peak6,034,386,944B and canonicalphase2,617,640,576B exactly unchanged; finalused/physical/pending0. Other ratio/state families already passed the identical kernel/graph in a8596701. Component does not establish full loaded-model owner placement or official model quality; the optionalMXFP8shared baseline issue in a8596701 remains separate and was not weakened.

No CPY implementation in this commit. A source-only shared16Bcopy plan remains in concat-stager-gate/CPY_PLAN.md and requires a separately qualified actual CONT/copy graph control before any broad change.
