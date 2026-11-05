# Host-side copy boundary attribution

Scope: finalized HTTP∩CPU-gate interval171.510089068s, one marker-owner OS thread388278. Interval unions and disjoint innermost API intersections are used; API duration sums are not wall attribution.

Recorded kernel absence totals28.271220292s. Of this, copy/fill APIs occupy18.257470775s; hipMemcpy2DAsync alone13.584428115s. BF16-output-conversion→next-MXFP8-dequant gaps total12.076154620s, with11.524748876s inside hipMemcpy2DAsync (~95.4%). The following kernel's launch API starts during these gaps for12.0584s; it was already submitted before only0.0178s. This supports a host submission boundary target, without proving every API millisecond removable.

The complete owner hipMemcpy2DAsync interval union is46.135449574s:32.551021459s overlaps recorded kernels and13.584428115s lies outside them. The original SDK collection omitted memory-copy-trace: kernel absence can include SDMA activity and is **not GPU-global idle**. The controlled output-A fixture must collect memory-copy trace as well.

Source pin: `ggml_cuda_cpy_tensor_2d`, ggml-cuda.cu's nb0==type-size/noncontiguous-row branch calls hipMemcpy2DAsync. Grouped MLA output-A permutes F32[4096,8,2048] to[4096,2048,8], strides[4,131072,16384] bytes. Each group packs32MiB F32 then converts16MiB BF16 for MXFP8[4096,1024,8] BLAS. Neighbor kernel counts match4,194,304 weight elements,8,388,608 input elements and2,097,152 output elements. The proposed fused conversion removes64MiB logical traffic/group (512MiB across8groups), preserving the same BF16 input/output boundaries. It does not remove weight dequantization or change GEMM math.

Signal CPU sampling's logical thread4 contains the actual stager/graph execution calltree (167.410s CPU); logical IDs are not OS TIDs. Its dominant exclusive samples are ROCr code131.220s, libc code18.020s and another ROCr site10.580s. These aggregate CPU samples support runtime involvement, but10ms sampling cannot attribute individual2ms gaps or establish wall fractions. Full experiment paths and finalized launch/control receipts are retained beside this file; local text reports are `/home/llm-server/.cache/ds41-runs/cpu-hip-thread4.txt` and `cpu-hip-functions-calltree.txt`.

Reproduce: `python3 bench/analyze_cpu_hip_gaps.py /home/llm-server/ds41-benchmarks/prefill1000/four16k-cpu-hip-profile-v1 --output /tmp/gaps.json`. CPU selftest: `python3 bench/analyze_cpu_hip_gaps.py --selftest`.
