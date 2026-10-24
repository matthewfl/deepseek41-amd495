# Six replay slots within existing admission

The paired q2/q3/q4 verifier can rotate six graph owners. This experiment raises only cache slots from four to six. It retains 8,192 HIP nodes per accepted executable, 32,768 accepted nodes in total, 8 MiB total signatures, the 16 MiB metadata pool, and the dedicated 256 MiB replay reservation. The ordinary 1 GiB opaque allowance remains separate and unchanged. Extra entry objects are charged through the existing pinned workspace allocator. This is a performance experiment, not a throughput qualification.

## Model-free validation

Built an isolated backend translation unit and maintained fixture using the root native build's compile/link commands; other native objects were read-only. Assertions remained enabled. Commands, under the shared GPU/build lock:

```
flock /home/llm-server/.cache/ds41-gpu.lock python3 /tmp/build-replay6.py
flock /home/llm-server/.cache/ds41-gpu.lock timeout 90s python3 /tmp/run-replay6.py
```

The scripts are archived in `docs/evidence/replay-six/`; their paths name the tested worktree/root build. GDB returned 0 and reported normal exit, PID 1859779. `git diff --check` passed.

* Six independent q2/q3/q4 owners: six actual captures, 24 exact changed-input replays without churn. Seventh owner matches its independent eager oracle and evicts exactly one LRU signature/executable. Range and arena retirement each clear all six owners.
* Six 5,000-node graphs: 30,000 actual accepted HIP nodes; twelve exact replays. Held metadata 11,895,488 bytes, active metadata 14,039,184 / 16,777,216; signature capacity 2,143,026 / 8,388,608.
* Five 6,500-node executables retain 32,500 accepted nodes. A sixth candidate records 8,192 nodes (40,692 existing-plus-recorded), then is rejected before instantiation. Five accepted executables survive, accepted counters stay within 32,768, and eager fallback is exact.
* Existing q1–5 mixed compact/native pointer and codec transitions replay with bitwise exact outputs and journals. TLS policy, dynamic uploads, missing lease, denied arena and teardown checks remain enabled.

## Physical-memory limits of this evidence

The node cap applies to accepted/cached graphs, not every transient captured graph before its node count can be queried. With six slots, transient recorded nodes can exceed 32,768 before rejection; no universal pre-query allocation ceiling is claimed. HIP fixed per-executable overhead is covered conservatively by the existing explicit replay reservation, rather than proven proportional to nodes.

Samples occur after synchronous calls, after a rejected graph has already been destroyed. They are post-call observations, **not transient driver allocation peaks**. Six 5,000-node captures increased sampled RSS by 59,322,368 bytes and reduced sampled HIP free memory by 25,346,048. The overaggregate case increased sampled RSS by 35,434,496 and reduced sampled HIP free memory by 17,981,440. These counters overlap and must not be summed. Each sampled RSS growth was below the existing 268,435,456-byte replay reservation. This does not prove a hard allocator-enforced physical ceiling. Full serving still requires ordinary residual/headroom, zero-swap and process-memory checks; actual six target variants may be rejected if their aggregate exceeds the unchanged caps.


## Integrated native validation

The main native server and maintained replay fixture built successfully from
`5eaae0e` with 32 build threads. The real GPU CTest
`ds41-gpu-eager-replay` passed in 1.67 seconds without skipping. The fixture
keeps the exact-output, six-owner, seventh LRU, aggregate rejection and adaptive
q1–q5 journal assertions enabled. Build and test output are retained at
`~/.cache/ds41-runs/replay6-integrated-build.log` and
`~/.cache/ds41-runs/replay6-integrated-test.log`. This correctness result does
not establish a whole-model throughput gain.
