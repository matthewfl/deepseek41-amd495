# BN256 qualification plan (now measured)

The initial five compact-GU VGPR spills are a resource concern, not evidence of slower execution. The valid candidate is retained. No additional geometry or tuning is proposed.

`bench/qualify_prefill_bn256.py` prepares a plan by default. Preparation was exercised CPU-only during the live server: no compilation, backend/device initialization, library loading, or GPU execution. It verifies baseline/candidate core/base/CPU GGML library bytes match. Frozen HIP libraries share SONAME `libggml-hip.so.0`; their dependencies are bound to the explicit private LD_LIBRARY_PATH, overriding mutable main-build RUNPATH entries. Public ABI headers are snapshotted from the original paired source revision74938da. Both frozen libraries came from that paired build; only the private candidate MMB object differs.

Run **only after explicit GPU-free release**:

```sh
python3 bench/qualify_prefill_bn256.py \
  --frozen-root /home/llm-server/.cache/ds41-runs/prefill-bn256 \
  --payload-dir /home/llm-server/.cache/ds41-runs/prefill-native-big-payloads \
  --output /home/llm-server/.cache/ds41-runs/prefill-bn256-qualification \
  --run
```

The same command without `--run` only prepares source/headers/plan. Execution takes the shared `~/.cache/ds41-gpu.lock` nonblocking; if occupied, it fails immediately. No silent queue behind a live server. No MMB rebuild is needed: the existing candidate binary with five spills is used. Only the maintained benchmark TU compiles against frozen headers/libraries.

One immutable executable, baseline then candidate, each under batch gdb with child-exit status and bounded process-group timeout. DimensionsE384/D5120/H2304, six unique routes/token, four4096 owners versus packed16384; authentic48native plus336compact experts; uniform256/expert, hot112–684/expert, disjoint stream96. Five alternating event repeats, discard first two, median of three; same graph capture/replay and full routing/shared/packing/combine scope. Expected complete window roughly90seconds, hard limits120seconds compile and180seconds per debugger process. Output dumping occurs after all event timing.

Qualification requires all three per-library split/packed results and capture replays to report bitwise equality, zero NMSE/maxabs, normal debugger exit, then exact full cross-library output comparison (1,006,632,960bytes). Resources, commands, headers/source hashes, raw debugger logs and output SHA256 are retained. No quality-policy change, serving throughput claim, production integration, or production4096-member admission follows automatically. Timing can then accept or reject this one measured candidate; spills alone do not decide.

Current status: **READY, WAITING FOR EXPLICIT GPU-FREE RELEASE**. No compile/GPU job is queued during single128K/matched64K server priority.

Measured follow-up: `evidence/prefill-bn256-measured-2026-11-04/` records exact outputs and modest1.00–1.13x packed gains. No integration or further tuning. The preparation/run instructions above remain the reproducible driver contract.
