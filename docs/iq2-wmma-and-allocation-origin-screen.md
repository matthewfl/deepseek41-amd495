# Bounded IQ2 WMMA and allocation-origin screens

Both screens are model-free, official D5120/H2304/R6 encoded IQ2_XXS gate/up plus Q2_K down pipelines. Build with `hipcc -O3 -UNDEBUG -DGGML_USE_HIP --offload-arch=gfx1151 -std=c++20`, ggml/src and ggml/include from the current root checkout; compile/run under the shared GPU flock. Neither modifies production kernels. Source is in tests/runtime/screen_iq2_wmma.cu and screen_ffn_allocation_origin.cu. No model loading or hardware changes occurred.

## Narrow-column integer WMMA support/reject

The prototype reuses the existing Gufo-derived mmb-w8a8.cuh signed-int8 WMMA primitive and its lane layout. A wave handles16 weight rows; the one activation vector is replicated into all16 token columns. Four waves cover64rows/CTA. It decodes the original IQ2 signed codebook bytes and performs two16-K matrix operations per32-K segment. Integer products, ls multiplication, integer /8 truncation, and original F32 block-scale product are retained. Across-block F32 accumulation association changes. This avoids full weight expansion and new codec/quantization changes.

An initial103VGPR/0LDS/0private/0spill version retained eight F32 outputs per lane and selected the useful column. One concrete repair selects/shuffles the appropriate integer fragment first and accumulates only the lane's row, reducing resources to77VGPR/0LDS/0private/0spills, launch bounds128. This prevents dismissing an accidental spill/LDS implementation bug as a hardware limitation. The repair did not improve the full pipeline.

| Version | q | Baseline full pipeline ms | Candidate full pipeline ms |
|---|---:|---:|---:|
| Initial | 2 | .653–.665 | 4.867–5.035 |
| Initial | 3 | .975–.978 | 7.094–7.104 |
| Scalar accumulator repair | 2 | .650–.676 | 4.756–5.106 |
| Scalar accumulator repair | 3 | .962–.965 | 7.895–8.443 |

All q2 outputs were bitexact. q3 output NMSE was1.596–1.608e-8, maxabs .00122547 versus the independent existing whole-pipeline implementation, within the maintained adaptive oracle's1e-6 NMSE threshold. The first exploratory run used1e-8 and stopped on q3; the completed runs use the established1e-6 criterion. These results are not a full production quality qualification or independent F64 oracle. Numerical nonidentity was not used to reject the path: the large measured performance regression rejects this implementation. Raw results, errors and repaired resources are preserved in evidence/iq2-wmma*. Three rotated trials per q with12/18 independent experts exceed L2; event timings cover the entire pipeline, not just WMMA instructions.

This is a narrow-N baseline prototype, not proof that every tiled WMMA design is unviable. It serializes160 per32-K decode/matrix/scale steps per output row tile while using only one meaningful token column. Coalesced multi-stage dequant tiles could improve that implementation, but would be a materially larger custom kernel project. There is no measured support for replacing the existing compact pipeline with this version or beginning another parameter sweep.

## Actual host allocation origin

The original payload-floor fixture allocates weights using hipMalloc. RuntimePinnedExpertStorage instead uses hipHostMallocNonCoherent followed by hipHostGetDevicePointer and requires identical host/device addresses; native mapped weights additionally use Mapped. The follow-up changes **only weight allocation** to the runtime's NonCoherent path, preserving input/workspace/output allocation, encoded bytes/RNG, kernels, trials, routes, and checksum sinks. It does not compare against default coherent host allocation and makes no claim about that separate mode.

Four processes ran A/B/B/A: hipMalloc, NonCoherent, NonCoherent, hipMalloc. Each allocated96 independent expert payloads (>L2), tested q2/q3 and compact/approximately6%native mixtures, nine rotated trials per case, and five event-timed repeats. All144 cases passed exact payload checksums and finite output checks.

| q3 case | hipMalloc runs0/3 median ms | NonCoherent runs1/2 median ms |
|---|---|---|
| Compact pipeline | .980249 /1.029177 |1.001649 /.980817 |
| Compact checksum load | .849841 /.852793 | .839505 /.842121 |
| Mixed pipeline |1.142505 /1.146809 |1.104529 /1.091017 |
| Mixed checksum load | .892809 /.887857 | .881969 /.888897 |

Raw144-case CSVs are evidence/ffn-allocation-origin-{0,1,2,3}.csv. Small process/order variations remain, so this is not evidence to promote either allocator for a few percent. It rules out a large NonCoherent host-aperture penalty on this hardware for the tested exact workload. The earlier checksum/actual gap therefore is not explained by comparing hipMalloc with an inherently slower runtime allocation origin.
