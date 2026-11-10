# Prepared unprivileged UMC calibration and current BIG-stage children

PREPARED ONLY: host compilation and CPU-only protocol serialization pass. Neither GPU child has been executed or numerically qualified in this preparation. No MSR access, root request, GPU initialization or device execution occurred. Parent must review, then qualify under unprivileged GDB/shared flock before issuing the separately reviewed root coordinator command.

Sources: `bench/umc_phase_protocol.h`, `bench/umc_memory_child.cu`, `bench/umc_ffn_stage_phases.inc`, and `bench/prepare_umc_children.py`. The latter reuses the qualified `bench/adjacent_hist_ffn.cpp` owner/weights/input/output fixture to generate a stage-only host variant. Current HIP DSO stays unchanged at02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c; no new expert kernel is compiled. Tiny calibration read/init/write kernels are compiled separately.

Frozen job list `/home/llm-server/.cache/ds41-runs/umc-children-v1/jobs.json`, copied here, has exact argv, environment, all source/runtime/payload/input pins and phase order. Each child asserts UID/EUID1001. Child never acquires root privileges. The root coordinator owns counter setup/restoration and the shared GPU lock; children only execute ordinary HIP work. Job startup timeout90s, each phase30s, exit30s. The parent owns calibration acceptance and physical-byte interpretation.

## Protocol

Only JSONL appears on stdout: READY(type/phase/metadata), wait for matching GO; DONE(type/phase/timings/metadata), wait for matching ACK; validate outside the counter window; next READY. Existing GGML logs are redirected to stderr through a duplicated protocol descriptor. Final PASS includes actual numerical/guard status, and for FFN also immutable status. The tiny CPU-only check proves READY/GO/DONE/ACK/PASS serialization/parser interoperability without invoking HIP.

## Memory calibration

Phase order: idle_before; read_512MiB/read_1GiB/read_2GiB; write_512MiB/write_1GiB/write_2GiB; read_cache_8MiB; idle_after.

Large phases use exactly1024 passes:512GiB/1TiB/2TiB logical payload respectively, a1:2:4 total-byte range. Capture16 nodes/bundle and submit64 bundles; event timestamps cover all bundles, so host submission gaps are included. Cache case captures256 read nodes/bundle and repeats until>=1.1s aggregate GPU event work, reporting exact bundle/pass counts. Both idle windows hold1.1s with no GPU work. READY/DONE include traffic_kind, buffer_bytes, repeats, gpu_ms, child_wall_ns, logical_read_bytes/logical_write_bytes. Cache READY has repeats0/adaptive_passes=true; its final exact counts come in DONE.

The validated `screen_memory_read_roof.cu` read kernel and observable640-block checksum are reused verbatim. Input words are increasing finite integers; expected sum is n(n-1)/2. Read results and input/output boundary guards are checked before READY and after ACK. Write kernel uses varied per-element32-bit arithmetic and a DISTINCT seed17+j for each captured node, followed by full CPU readback/reference checks before/after the phase. Write checks stream32MiB chunks outside counter windows. Prefix and footprint-end128-byte guards catch boundary writes. Payload is preallocated; initialization, warm bundles and all validations occur outside GO/DONE.

Logical bytes count exact source input/output payload. Read kernel also writes640*8 bytes per pass for observable reduction results. Source-global payload fields are separate from unknown physical request/line traffic. GPU event completion establishes kernel completion, not forced DRAM writeback: a remaining MALL dirty tail is not flushed inside the measured window; even a32MiB tail is negligible against the minimum512GiB write payload. The root calibration gate owns idle/background/linearity/read-write-mask/cache acceptance and64B/CAS validation.

## Current FFN BIG stages

Phase order: compactGU_BIG,compactDOWN_BIG,nativeGU_BIG,nativeDOWN_BIG. Capture the actual current-library first8192-row packet in the qualified adjacent histogram fixture. It has exact retained layer0 counts/formats (eight native experts), reconstructed six-unique-expert token assignments, synthetic finite compact/input/shared data and authentic native payloads. The adjacent8188 reference remains owned and validated, but is not included in the filtered BIG-stage work.

Select actual captured kernel nodes in topological order, verifying current BIG template names, exact grid/block, and source owner lifetime. Clone/prune a captured producer prefix through the selected node to establish the original operand/output boundary; instantiate a one-node graph from the SAME kernel parameters. Repeated stage calls use the exact production function and owners; no copied matrix kernel or decoder variant is introduced. Three warm stage calls and a byte-exact output-region oracle precede READY. Each counter phase repeats only that BIG kernel until>=1.1s aggregate GPU event work. DONE includes exact repeats, useful_flops_per_call, valid route counts, issued16 rows/FLOPs, active experts/descriptors, kernel symbol/grid/block, stage_scope='BIG only' and fixture-scope warning. Sentinel capacity is not useful work.

Logical total read/write request bytes remain null because encoded weights, gather reuse, wave references and actual request traffic are different domains. Semantic output/route-input/unique encoded-weight bytes are labelled separately. Root UMC counters supply physical-byte estimates only AFTER calibration passes. Report each stage's same-pass bytes/duration/useful TFLOP/s individually; never sum GB/s.

After ACK, full BF16 hidden or F32 routed output region compares byte-exact against its prefix oracle, then the complete original graph reproduces all83,865,600 final output words. Input/tables, full compact/native payload checks, poisoned captured replay and output boundary guards remain from the qualified parent fixture. Final stage PASS asserts numerical_pass, immutable_pass and guards_pass. This is warmed fixed-histogram stage traffic, not cold full-server layer traffic or a serving throughput measurement.
