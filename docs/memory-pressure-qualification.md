# Qualifying automatic memory adaptation on the real model

Current completed pressure/demand evidence and its limits are summarized in
[STATUS.md](STATUS.md). Procedures and dated intermediate results below are
retained for repeating affected checks, not a list of current missing features.

This runbook describes how to establish that actual kernel memory-controller signals
reach the running server, retire optional versions before baseline experts,
and allow ordinary HTTP inference to recover. It is a lifecycle test, not a
throughput benchmark or a quantization-quality evaluation. Run it after the
idle-learning qualification, with one GPU owner and no simultaneous benchmarks.
The existing checkpoint converter and Codex must stay in their existing cgroups.

## Launch an isolated, manually started server

This machine has systemd 262. Its installed `systemd.resource-control(5)`
documents `Delegate=memory` and `DelegateSubgroup=` (introduced in 254).
The current Codex process belongs to another user's tmux scope, whose memory
controller files are owned by uid 1000 and are not writable by llm-server. Do not alter that shared scope or its limits.
A process cannot generally move itself from there into an unrelated delegated
unit without permission on their common ancestor. The launch below starts a
new process directly in its own unit instead.

The `llm-server` user manager is now available with a writable memory
controller. A transient probe on 2026-10-21 successfully created the dedicated
leaf below with unlimited soft/hard memlock and a 524,288 descriptor limit.
No root command is needed for this machine's current setup. This probe establishes
delegation only; it is not a full-model pressure result.

After stopping the existing server, launch through the user manager. This uses
the normal launcher, preparation and GPU lock, creates no persistent service,
and enables no boot startup:

```sh
systemd-run --user --unit=ds41-pressure-test --collect --service-type=exec \
  --setenv=DS41_GPU_LOCK=/home/llm-server/.cache/ds41-gpu.lock \
  --property=Delegate=memory --property=DelegateSubgroup=supervisor \
  --property=WorkingDirectory=/home/llm-server/ds41-adaptive-runtime \
  --property=LimitMEMLOCK=infinity --property=LimitNOFILE=524288 \
  /home/llm-server/ds41-adaptive-runtime/.venv/bin/python /home/llm-server/ds41-adaptive-runtime/tools/run_pressure_cgroup.py \
  --config /home/llm-server/ds41-adaptive-runtime/config/local.toml
```

`run_pressure_cgroup.py` discovers its own membership, verifies the delegated
root has no processes, enables its delegated memory controller, and creates a
`server` child as `llm-server`. That makes the child's `memory.high` writable
by this user. It moves only its own PID into that child and then execs
`tools/server.py --config ...`; the native server inherits the membership.
It refuses incompatible delegation rather than changing ownership or moving
other processes. Any startup preparation finishes before pressure is applied;
the already-running external conversion process is never moved.

The expected leaf is
`/sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service/app.slice/ds41-pressure-test.service/server`.
Check the unit's startup log with `journalctl --user -u ds41-pressure-test`, wait for
HTTP readiness, and verify the printed cgroup path, server PID membership,
`memory.high` writability, and `memory.max` equal to `max` before proceeding.
If an ancestor imposes a smaller limit, record it and reassess the test rather
than attempting to override that ancestor. The helper does not set a limit.

## Use the bounded sampler

The manual `tools/qualify_pressure.py` client defaults to limit sampling and
restoration, with no inference traffic. It invokes no root commands.
After the isolated server is ready, run from the repository as `llm-server`:

```sh
python3 tools/qualify_pressure.py \
  --leaf /sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service/app.slice/ds41-pressure-test.service/server \
  --pid "$(systemctl --user show --property=MainPID --value ds41-pressure-test.service)" \
  --phase moderate --seconds 15 --recovery-seconds 45 \
  --output ~/ds41-results/pressure-moderate.json
```

Review that artifact before a separate `--phase severe --seconds 10` invocation
with another output filename. `--phase recovery --seconds 45` observes the
unconstrained leaf without applying a limit. Moderate phases are capped at
30 seconds, severe phases at ten, and recovery observations at 60. The tool
checks the dedicated leaf, sole server PID, process start identity/executable,
and ownership of the local HTTP listening socket. It refuses an existing hard
or soft limit, a shared process group, unhealthy/stale telemetry, swap, or a
busy baseline. Full kernel and HTTP metrics snapshots are saved incrementally.

The soft limit is restored to `max` in `finally`, including exceptions,
Ctrl-C, SIGTERM and SIGHUP. SIGKILL or power loss cannot execute cleanup; keep
the recovery command below available. An early HTTP failure, changed PID,
stale/swap/poisoned telemetry, or new kernel OOM aborts the phase and restores
the limit. Zero PSI is compatible with the headroom-constraint test.

The summary distinguishes an observed soft limit from the server actually
reporting a reserve-only or severe decision. Optional charge reduction,
baseline holes and reload counters are separate observations. It does not
claim physical retirement order from aggregate snapshots, routed demand
restoration. Request completion is untested unless the optional request phase
below is enabled or the separately controlled HTTP observations are captured. Fake-filesystem CPU tests verify
the client, not the full-model pressure lifecycle.

To send one explicit recovery request, prepare a normal chat JSON file with
`messages` and `max_tokens` (1–128). Add `--request-json request.json
--request-seconds 120` to the sampler command. The tool fixes only streaming
transport (`stream` and usage reporting), preserving generation parameters.
It sends the request once, immediately **after** `memory.high=max` is restored,
before idle recovery sampling. It never extends the severe constraint or
retries an ambiguous failed request. The request has its own wall cap of at
most 600 seconds; the default remains no request.

The artifact includes request usage/timing/content, before/after kernel and
metrics snapshots, and any client/server error. A complete SSE response needs
final usage and `[DONE]`, with positive generated tokens. Holes immediately
before the request, increased reload bytes during it, healthy zero-swap
completion, and subsequent quiet recovery are separate evidence fields. Even
when all occur, aggregate reload counters cannot distinguish routed on-demand
loading from background broad recovery. This phase proves post-limit request
recovery; it does not prove waiting under a sustained cap or exact route-level
attribution. A rejected or incomplete stream fails the tool with evidence saved.

## Witness pressure onset during an active request

The optional `--active-request` mode accepts `--phase moderate` or `--phase severe`, explicit
`--request-json`, and an isolated native-only leaf as above. For example, add
`--active-request --request-json request.json --request-seconds 120` to a
moderate invocation. The initial baseline must still be idle, healthy and fresh,
with `owner_snapshot_valid=true` and positive `owner.optional_physical_bytes`.
The tool submits exactly one request in a worker, waits at most ten seconds
for positive HTTP active-request and inference-foreground counters, and requires
optional bytes to remain resident. It applies the limit only after that witness
and requires another active snapshot with the limit present. A request that
finishes too quickly fails this qualification without an automatic retry.

`owner.hot_bytes` is booked admission, including pending allocations; it is
not proof of materialized residency. Active mode requires the separate physical
ledger field and refuses older binaries that do not expose it.

The request's entire deadline includes the witness, pressure interval and
completion wait. The moderate interval remains at most thirty seconds; the
limit is restored in `finally` before waiting for completion. The artifact saves
request completion timing, health and physical optional-byte changes. New
baseline holes during this moderate test fail the tool. Optional retirement
under the limit with no new holes and a healthy completed request is reported
as an observed scope; reserve-only policy may legitimately retain the optional
owners, in which case retirement is **not established**. Completion may occur
before restoration; it is checked again afterward. Aggregate snapshots still
cannot prove exact physical retirement order, nor does this mode induce or
claim PSI pressure. The default idle sampler and post-restore request behavior
are unchanged.

## Bounded first experiment

Use `memory.high`, never lower `memory.max`. Setting a soft limit above the
current charge supplies a real cgroup headroom constraint without deliberately
allocating a competing 15–20 GiB workload or forcing global memory pressure.
The runtime currently includes both `memory.high` and `memory.max` in its
headroom calculation. This tests that constraint response; zero PSI is possible
and must not be reported as a PSI-pressure test.

First save the build commit, launch config, full server log, and baseline
`/metrics`. Verify `backend.memory.sample_valid`, a fresh sample, zero process
swap, no poisoned backend, and no active requests. A useful first sequence is:

1. Run a normal 1K prompt with 32 output tokens (deadline 120 seconds). Save the
   ordinary benchmark JSON. This establishes functioning inference before limits.
2. For 15 seconds, set `memory.high` to `memory.current` plus
   `backend.memory.required_unallocated_bytes` minus 512 MiB, but never less
   than `memory.current` plus 9 GiB. This should create a reserve-only moderate
   decision when enough future workspace remains. Poll once per second. Expect
   native optional growth to pause. Reserve-only policy can retain its frozen,
   already-owned optional footprint and replace within that ceiling; this stage
   does not require optional retirement. Retirement is tested under an actual
   headroom deficit below. Do not infer reclaimed bytes from a policy label.
3. Restore `memory.high` to `max` and allow up to 45 seconds for the 30-second
   recovery hold. Record quiet/recovery transitions and any remaining expert
   holes. Repeat the short request if no inference fault occurred.
4. Only after the preceding stage passes, hold `memory.high` at the current
   charge plus 6 GiB for **at most ten seconds**, while idle. The runtime's
   8 GiB host reserve makes this a severe headroom decision. Optional retirement
   must happen first. Baseline holes are evidence only if optional bytes reach
   zero and `baseline.missing_groups` subsequently increases. Do not keep
   tightening the limit if it does not happen within this bounded window. If
   actual holes are observed, start one short HTTP request in another terminal
   before releasing the cap; never wait for that request before restoring the
   limit. Keep this distinct from the earlier reserve-only stage.
5. Restore `max` unconditionally at the ten-second deadline, then let that
   pending request finish (120-second request deadline). If no request was
   started during observed holes, submit a different short request afterward
   and label it only as recovery evidence. Record whether baseline groups reload, the request
   finishes, and subsequent requests remain usable. A request pending during
   pressure must not turn a recoverable hole into HTTP 503 or a process crash.
   Cancellation and queue latency are separate observations from successful
   completion. Do not require the same generated text after precision changes.

The short-request command, launched from the repository in a second terminal, is:

```sh
python3 tools/benchmark.py --context-tokens 1024 --output-tokens 32 \
  --deadline 120 --output ~/ds41-results/memory-pressure-request.json
```

The controlled portion should take under five minutes. No request benchmark
may exceed ten minutes. Do not run the full 64K workload under the severe cap
in this first experiment: its extra working set confounds the lifecycle check.
Keep a separate terminal ready to restore the soft limit. This self-restoring
command is an example for the ten-second severe stage; it records the real
kernel charge and limit and cannot leave the lower limit installed after a
normal Python exception or keyboard interrupt:

```sh
python3 - <<'PY'
import json
from pathlib import Path
import signal
import time
from urllib.request import urlopen

leaf = Path('/sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service/app.slice/ds41-pressure-test.service/server')
limit = leaf / 'memory.high'
assert limit.read_text().strip() == 'max'
assert (leaf / 'memory.max').read_text().strip() == 'max'
output = Path.home() / 'ds41-results/memory-pressure-severe.jsonl'
output.parent.mkdir(parents=True, exist_ok=True)
def expired(_signum, _frame):
    raise TimeoutError('ten-second pressure window ended')
signal.signal(signal.SIGALRM, expired)
try:
    current = int((leaf / 'memory.current').read_text())
    limit.write_text(str(current + (6 << 30)))
    signal.alarm(10)
    with output.open('w') as log:
        for _ in range(10):
            with urlopen('http://127.0.0.1:8142/metrics', timeout=2) as response:
                metrics = json.load(response)
            record = {'time': time.time(), 'metrics': metrics,
                      'memory_current': (leaf / 'memory.current').read_text().strip(),
                      'memory_high': limit.read_text().strip(),
                      'memory_events': (leaf / 'memory.events').read_text()}
            log.write(json.dumps(record) + '\n')
            log.flush()
            time.sleep(1)
except TimeoutError:
    pass
finally:
    signal.alarm(0)
    limit.write_text('max')
PY
```

Terminate this stage immediately if the server is poisoned, swap appears,
`memory.events` reports OOM, or HTTP metrics stop responding; always restore
`max`. A hard kill or power loss cannot execute Python's `finally`, so the
separate recovery command is:

```sh
printf 'max\n' > /sys/fs/cgroup/user.slice/user-1001.slice/user@1001.service/app.slice/ds41-pressure-test.service/server/memory.high
```

At the end, stop the transient unit explicitly:

```sh
systemctl --user stop ds41-pressure-test
```

## Evidence and limits

Save the full metrics objects, not just a success label. In particular:

| Observation | Metrics / kernel evidence |
| --- | --- |
| Actual sampled constraint | `backend.memory`: sample age, effective/cgroup headroom, required reserve, reason, severe, reserve-only, PSI, swap; `memory.current/high/events` |
| Optional-first retirement | `backend.owner.optional_physical_bytes`, hot versions, maintenance pause, then baseline missing/reclaimed bytes |
| Admitted workspace remains available | Workspace capacity/physical/unallocated, no mandatory-bank failure, successful HTTP completion |
| Missing expert recovery | Baseline missing, reclaimed and reloaded bytes before/during/after the request |
| Request and cache behavior | Complete HTTP/SSE response, usage, latency, cached-prefix counts if a real continuation is used |
| Recovery | Restored kernel limit, decisions progressing through recovery to quiet, another successful request |

A missing owner snapshot or a telemetry sample older than the stage is
inconclusive. A useful optional-first test needs optional owners present; zero
optional bytes at baseline cannot demonstrate optional eviction. Likewise,
zero baseline holes does not demonstrate demand restoration. Background broad
recovery may reload groups before a request starts; label that as broad
recovery, not routed-only demand. Proving demand-only behavior under a sustained
cap needs a later, carefully sized test with enough physical headroom for
replacement groups and actual observed missing groups. Do not hold a request
indefinitely when the kernel has insufficient space to restore its experts.

Current fixtures cover smaller, specific parts of this chain:

| Fixture | What is established | What it does not establish |
| --- | --- | --- |
| `memory_pressure` | Kernel text parsing, ancestor cgroup constraints, decision thresholds, recovery and reserve accounting | A real kernel signal causing model reclamation |
| `idle_workspace` / `execution_admission` | Bank-admitted idle scratch, retirement before foreground wake, nested admission/cancellation races | Real HTTP wait/cancel behavior during a full-model pressure event |
| GPU `registry_coverage` | Injected severe decision, foreground drain, leased-group retention, asynchronous recovery | Kernel-driven full-model reclaim or all HTTP lifecycle paths |
| GPU `expert_demand_catalog` / `expert_demand_graph` | Bounded restore, duplicate/active leases, source failure/cancel wakeup, real GGML generic/typed expert reads after eviction | Full checkpoint routing diversity, disk latency, or concurrent request recovery |
| GPU `graph_host_mapping` | Admitted, locked host mapping capabilities survive production wrappers; real kernel reads/writes and budget refunds | Entire 64K request memory lifetime under external pressure |
| Full-model 64K benchmarks | Successful mapped workspace, pinned payload path, useful throughput in the tested quiet setup | Pressure-response correctness or learned compact publication |

No new unsafe runtime defect was established by this review. The material gap
is integration evidence: the existing synthetic tests inject pressure decisions
or explicitly grant reclamation, rather than proving the complete real-kernel
signal to full-model HTTP recovery path. This procedure closes that gap in
stages without presenting a synthetic fixture as a full-model qualification.

The baseline catalog also reports cumulative `demand_wait_count` and
`demand_wait_ns` (missing-group waits, including cancelled waits), and
`demand_loaded_groups`/`demand_loaded_bytes` for worker loads selected by the
demand queue. Resident leases do not increment these counters. Quiet background
loads contribute only to `reloaded_bytes`; a background load already in flight
can satisfy a later waiter without becoming a demand-selected load. The optional
request phase records deltas when these fields exist and labels combined wait
and worker-load evidence separately. Older servers retain the conservative
aggregate-counter fallback. These are catalog totals, not a per-sequence or
per-expert precision ledger.

Active severe runs remain limited to ten seconds and may create baseline holes.
The tool restores `memory.high` before waiting for the same request to finish.
A new `owner.baseline_reclaim_grant` receipt records that both optional booked
and physical ledgers were empty at the source-owned grant; a subsequent increase
in reclaimed bytes proves that grant led to physical reclamation. This does not
prove the grant happened while the HTTP request was active: foreground ownership
may defer it until a safe boundary. Missing or stale receipts leave ordering
unestablished. No receipt substitutes for positive physical optional ownership
before pressure, actual retirement, successful completion, and healthy recovery.
