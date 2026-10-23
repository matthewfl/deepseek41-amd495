# Dedicated Linux server process pinning

The dedicated server calls `pin_process_memory()` after parsing options and before loading the model or initializing its GPU backend. Linux requires an already-unlimited soft `RLIMIT_MEMLOCK`; unavailable limits or failed `mlockall(MCL_CURRENT|MCL_FUTURE|MCL_ONFAULT)` produce a clear startup failure. No new switch, pressure exception, admission increase or swap-ignore path is introduced. Help/argument errors still return before pinning.

This protects ordinary heap, thread stacks, executable/library pages and later anonymous allocations against swapping once touched, while avoiding eager population of huge unused VA regions. ONFAULT does not mean resident pages are free: it postpones population, then locks touched pages. `VmLck` includes marked virtual ranges and can be much larger than physical residency; it must not become a substitute for existing physical allocation/admission ledgers. Linux special VM_IO/PFNMAP regions are skipped by mlock because their device pages are already outside ordinary eviction. [Linux mlock manual](https://man7.org/linux/man-pages/man2/mlockall.2.html), [kernel special-VMA documentation](https://cdn.kernel.org/doc/html/latest/mm/unevictable-lru.html).

Fresh, exclusively owned read-only checkpoint **source** mappings opt out immediately after successful mmap, before any payload access. The helper uses `munlock` only on that newly owned source range. `DS4Mmap` and common `GgufMmap` cover target, draft and other GGUF readback sources; `open_expert_mmap` covers the expert worker's read-only target GGUF source. The latter is not its shared IPC result payload: writable shared transport mappings and anonymous owned payload/metadata mappings are unchanged. A failure to exclude a fresh source mapping cleans up mapping/FD and fails the load, rather than pinning a second unadmitted checkpoint copy. Model payload copied into owned buffers remains pinned. The CPU embedding owner can explicitly pin its retained tensor span after source-map exclusion, as before.

Audit of runtime mmap sites found the three read-only file-source constructors above; the remaining runtime sites allocate anonymous owner storage or writable shared IPC transport and are intentionally not unlocked. Official native expert source reads use pread into owned buffers, rather than a persistent safetensors mmap. Source-file cache thus remains reclaimable during startup dense copies and subsequent worker reads. Existing explicit owner `munlock`/`munmap` still retires dynamic experts and snapshots: a FUTURE default does not continuously re-lock an explicitly unlocked existing mapping. No global `munlockall` is added to server lifetime.

Executed bounded tests (2026-10-23), no model load:

- CPU production-helper test: PASS. Untouched64MiB anonymous and1GiB PROT_NONE mappings stayed nonresident. Future anonymous mapping acquired the lock flag without population; its first page became resident on touch. Fresh read-only source mapping lost the lock flag before reading, common GgufMmap also excluded its source, and a later explicit4KiB span pin worked. Explicit munlock+MADV_DONTNEED reclaimed a touched anonymous page. RSS3828→4056KiB, VmSwap0; VmLck1121376KiB demonstrates virtual marking is not physical charge. MADV_NOHUGEPAGE makes the page-count assertions independent of THP first-fault expansion.
- Actual HIP test under shared flock: PASS in0.70seconds including one-TU build. Pinning preceded HIP initialization. Mapped NonCoherent host allocation2MiB was GPU-written and CPU-verified, then freed. A segmented4expert VMM arena with2MiB/projection/expert and tail guards loaded one6MiB group, GPU-filled/CPU-verified, retired/refunded, and reloaded/retired again. Arena health and physical budget refunds remained correct. No expert/model file was read.

Reproduce CPU test:

```sh
g++ -std=c++17 -O0 -Iruntime/src tests/runtime/check_process_onfault_pinning.cpp -o /tmp/check_process_onfault_pinning
/tmp/check_process_onfault_pinning
```

Reproduce HIP test only with the coordinated GPU/build slot, holding `/home/llm-server/.cache/ds41-gpu.lock` across build/run:

```sh
g++ -std=c++17 -O0 -D__HIP_PLATFORM_AMD__ -Iruntime/src -I/opt/rocm/include \
  tests/runtime/check_process_pin_hip.cpp -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
  -lamdhip64 -pthread -o /tmp/check_process_pin_hip
/tmp/check_process_pin_hip
```

These tests establish bounded Linux/HIP compatibility and source exclusion, not that a full153GB startup has zero swap or that replay becomes eligible. The next full run must still verify process VmSwap0, actual resident-lease/replay counters, source-cache headroom, publication behavior, quality, and existing physical-capacity contracts.

## glibc trim and source-worker review

`release_unused_host_heap()` remains a best-effort request, not proof of physical reclamation. A bounded glibc experiment allocated16MiB in64KiB heap blocks, retained first/last owners, and freed the interior. Without global pinning, trim reduced RSS20260→4004KiB. With pinning, RSS20284→20280KiB: interior MADV_DONTNEED cannot reclaim the locked pages. **malloc_trim returned1 in both cases**, so even its success boolean is not a byte-refund receipt. After freeing both end owners and trimming, pinned RSS fell to3896KiB, confirming brk/unmap retirement still reclaims physical pages. No whole-heap unlock was used or proposed. Reproduce with `g++ -std=c++17 -O0 -Iruntime/src tests/runtime/check_process_pin_trim.cpp -o /tmp/check_process_pin_trim`, then run once without arguments and once with `pinned`.

This means process pinning can retain freed interior parser/graph heap pages and lower actual available memory. Existing startup/MTP boundaries read fresh LinuxPressureProbe samples after trimming; they do not mint capacity from the trim boolean, so retained pages cannot create phantom admission credit. Existing log text saying pages were released is stronger than this boolean establishes. Dynamic expert/pinned-owner storage uses explicit isolated munlock/munmap and remains the primary reliable physical reclamation path. Any future heap-layout optimization must preserve live heap/stack pinning and use real physical measurements.

The expert IPC exclusion was traced through its call site: `open_expert_mmap` maps the read-only GGUF source, `load_remote_moe_runtime` copies its selected payload into backend owners, and `close_expert_mmap` runs immediately after that load, before cached graph construction. Its separately created writable shared IPC result payload is never passed to the exclusion helper. This is a source-copy window, not a resident model buffer being unlocked.
