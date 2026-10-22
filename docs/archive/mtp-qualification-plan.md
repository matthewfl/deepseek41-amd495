> Historical record, archived 2026-10-22. Earlier plans and pending statements
> below are superseded by the [current status](../STATUS.md) and
> [documentation index](../README.md). Retained for provenance, not as a launch guide.

# Next normal MTP qualification run

Run this only after the current AR2 server has stopped and the GPU lock is free.
Use the repository's normal prepared-checkpoint launcher; do not bypass admission
or reuse a binary with mismatched libraries. These commands are a runbook, not
results. Each request phase has a 600-second deadline.

## Launch and record ownership

From `/home/llm-server/ds41-adaptive-runtime`:

```sh
RUN="$HOME/.cache/ds41-runs/official-integrated/normal-mtp-next"
mkdir -p "$RUN"
cp "$HOME/.cache/ds41-runs/official-integrated/concurrent-admitted/bank-lru-fixed/server.toml" "$RUN/server.toml"
python3 - "$RUN/server.toml" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
assert '[model]\n' in s and 'mtp =' not in s
p.write_text(s.replace('[model]\n', '[model]\nmtp = true\n', 1))
PY
python3 tools/server.py --config "$RUN/server.toml" --check
python3 tools/server.py --config "$RUN/server.toml" >"$RUN/server.log" 2>&1 &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" >"$RUN/launcher.pid"
git rev-parse HEAD >"$RUN/revision.txt"
sha256sum build/server/ds41-server >"$RUN/binary.sha256"
```

The copied configuration is local text-only, concurrency two, context 73,728,
chunk 8,192 and 32 CPU threads. Preparation resolves both official artifacts.
Schema checking alone proves neither artifact availability nor startup admission.
Wait for HTTP readiness in the log, then save `/metrics`, actual native PID/start
identity, command line and zero-swap memory state. Keep that same process alive
through continuation; a process restart destroys these in-memory prefix owners.
The launcher holds the shared exclusive GPU lock for its lifetime.

## Short execution and two-stream continuation

```sh
URL=http://127.0.0.1:8142
curl --fail --silent "$URL/metrics" >"$RUN/ready-metrics.json"
python3 tools/benchmark.py --url "$URL" --context-tokens 1024 \
  --output-tokens 32 --deadline 600 --require-speculation --output "$RUN/smoke.json"
python3 tools/qualify_concurrency.py --url "$URL" --context-tokens 1024 \
  --output-tokens 128 --deadline 600 --require-speculation --output "$RUN/pair-1k"
python3 tools/qualify_concurrency.py --url "$URL" --context-tokens 1024 \
  --output-tokens 128 --deadline 600 --require-speculation \
  --continue-from "$RUN/pair-1k" --output "$RUN/pair-1k-continued"
curl --fail --silent "$URL/metrics" >"$RUN/after-short-metrics.json"
```

Stop on a runtime/cache/speculation error and inspect the saved artifacts before
larger requests. The pair tool separately reports behavioral marker recall,
foreign-marker leakage and runtime validity. A marker failure alone does not
prove KV corruption. It requires two observed admitted requests; continuation
also requires observing two active decoders and small uncached suffixes. Each
stream must independently confirm speculative execution and a finite 0..1
acceptance ratio. Zero acceptance is valid execution evidence, not a speedup.
Early EOS does not qualify a fixed-output decode rate.

After the short gate passes, repeat the pair and its continuation at 8,192 tokens
in new result directories. Only then attempt 65,536 with 256 or 512 requested
outputs, preserving the same 600-second cap and per-stream output/EOS accounting.
Report cold end-to-end latency separately from queued/staged compute and cached
continuation. The single-stream 500/10 TPS targets do not imply concurrent targets.

## Draft unload/reload boundary: explicit remaining tool gap

There is currently **no public HTTP draft park/unpark control route**. The
loopback expert rollback API is unrelated. Neither killing/restarting the server
nor changing `mtp` in TOML tests drained draft reload with retained prefixes.
Do not report this lifecycle qualified from the commands above.

The next bounded lifecycle harness must execute the real backend controls on
the inference owner thread, using the actual loaded artifact:

1. While a real sequence is admitted, attempt draft unload. Require refusal;
   draft owner identity, active slots, session output and cache must be unchanged.
2. Finish/cancel and drain all requests. Retain a saved prompt prefix, then call
   `park(ParkTarget::DraftModel)` and verify draft tensors retire without dropping
   prefix pages/features or leaving draft tickets alive.
3. Call `unpark(ParkTarget::DraftModel)` from the same configured artifact under
   normal admission. Require genuine loading, not a pointer toggle.
4. Submit the saved continuation through HTTP. Require cached-prefix accounting,
   a small suffix, truthful speculation metadata and healthy output. Check owner
   retirement on graceful shutdown.

Existing GPU component tests prove bounded session isolation/finish and draft
owner cleanup; they do not prove this actual-file reload cycle. Adding a generic
HTTP lifecycle API is outside this focused qualifier change. Until a safe
owner-queued control seam exists, record this gate as pending rather than call
backend controls from an HTTP worker or debug thread.

The focused component lifecycle profile is registered and passes under GDB:

```sh
cmake --build build/server --target ds41-gpu-paged-mtp-engine -j4
ctest --test-dir build/server -R '^ds41-gpu-paged-mtp-engine-lifecycle$' --output-on-failure
```

Run only after the full-model process releases the GPU lock. This profile writes
a complete synthetic draft GGUF, runs real backend park/unpark on the execution
thread, and restores a retained engine prefix against an isolated q1 reference.
It covers the internal lifecycle without adding public control routes. Its small
artifact/bank does not replace actual official-artifact admission/reload acceptance.

The 2026-10-21 component run exited normally (inferior 1002118). Evidence:
`/tmp/ds41-draft-lifecycle-gdb.log`. Active refusal, genuine file-backed reload
and retained-prefix MTP matched the isolated q1 reference. No production runtime
change was required. Official-artifact reload remains a separate acceptance gate.
