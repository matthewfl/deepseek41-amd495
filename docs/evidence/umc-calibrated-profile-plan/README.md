# One bounded calibration and current-kernel counter suite

Prepared, reviewed and qualified without privileged execution. The user must
run the counter coordinator as root because the UMC MSRs are not exposed to
the limited user. All GPU children drop to llm-server UID/GID1001 and have no
capabilities or inherited MSR descriptor. No power setting changes.

The frozen plan includes six children and25 windows: known traffic calibration,
eight current BIG expert stages across native and actual PinnedExpertStorage
backing, and Q_B/output-B graph/GEMM controls with native/mapped workspace.
The17 memory/expert windows passed unprivileged GDB qualification in74.6s;
the eight dense windows passed in15.1s. These are protocol/numerical
qualifications, not calibrated traffic or a production TPS result.

The root coordinator has42 passing CPU-only tests across response, ownership,
protocol, calibration and units/restoration checks. It checks actual loaded
DSO paths/inodes/hashes before GO, refuses enabled counters, and restores all
attempted counters before child cleanup. Calibration failure stops later jobs.

Run once (output files must not already exist):

```sh
sudo prlimit --memlock=unlimited:unlimited -- python3 -B /home/llm-server/ds41-adaptive-runtime/tools/run_umc_profile.py --run --plan /home/llm-server/.cache/ds41-runs/umc-calibrated-profile-v1/plan.json --output /home/llm-server/ds41-adaptive-runtime/state/umc-profile-v1.json
```

Allow roughly two minutes, with a ten-minute overall watchdog. Do not forcibly
kill the root coordinator during restoration. `prlimit` changes only this
process and its children's memlock allowance, enabling the already-qualified
pinned owners; it does not edit global limits. The coordinator keeps counters
disabled during allocation, initialization and numerical readback. It uses
three documented CAS masks in each UMC and never accesses HWCR.

The [frozen plan](plan.json) pins executable/helper/DSO/source files.
Raw per-UMC counts, timestamp bounds, protocol, credentials and restoration
receipts will be saved under `state/umc-profile-v1.json*`. No physical-byte
claim is valid until the known-traffic scale, direction masks, background and
cache-reuse checks pass. Stage controls remain warm fixed-fixture measurements;
they do not establish cold-layer/full-model traffic or a new engine TPS.

After successful completion:

```sh
python3 tools/analyze_umc_profile.py state/umc-profile-v1.json --output state/umc-profile-v1-analysis.json
```

The output separates per-call GB, event duration, counter-window duration,
read/write GB/s and useful TF/s. It never sums rates across components.
