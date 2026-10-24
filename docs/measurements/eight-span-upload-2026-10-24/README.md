# Eight-span paged upload microproof: no production change

The existing synchronous setter is compared with eight existing tensor_set_async calls followed by one backend completion. Random byte data is regenerated outside each timing interval, execution order rotates across 31 samples per mode, and all eight destination spans are byte-checked after every completion. Sources remain live and unchanged through completion. No model, new kernel or production policy change.

| Width | Total bytes | Eight synchronous median | Eight async +one fence median | Saving |
| --- | ---: | ---: | ---: | ---: |
| q2 |934544|.152980 ms|.093910 ms|.059070 ms|
| q3 |1401816|.179360 ms|.108220 ms|.071140 ms|

The source uses actual admitted PinnedGraphMetadata mmap/mlock ownership and NumericUploadLayout spans, without extra HIP registration, matching the existing numeric upload owner. Additional embedding/row/position spans are placed in the same admitted test owner; this is a diagnostic layout, not a production scratch alias. An installed mandatory provider accounts for source ownership and existing setter staging. Provider teardown passes after trimming TLS staging. Assertions were explicitly enabled.

The eight shapes model embedding, adaptive rows, positive/negative positions, i32/i64 bundles, shared ratio1/2 gather maps and Engram keys for a 40-layer 5120-wide target at 64K. Gather extent is a representative q×(65536+32768+256) list rather than a captured live allocation; exact padded geometry varies. The measured improvement is only ~0.06–0.07 ms, so no production batching patch is warranted.

This all-eight batch is also an optimistic scheduling ceiling: real Engram keys arrive after prefix submission and the I/O consumer boundary. Preserving current overlap requires a separate late completion; moving keys earlier by waiting would change scheduling. The microproof does not measure actual graph execution, prefix overlap, cold page faults or end-to-end TPS.

Source: bench/paged_upload_batch.cpp; maintained target ds41-bench-paged-uploads. Actual isolated compiler/link arguments are attached. All build/GPU execution used `/home/llm-server/.cache/ds41-gpu.lock`; artifact directory `/home/llm-server/.cache/ds41-runs/eight-span-upload-v1`. Terminal exit 0; no full target load.
