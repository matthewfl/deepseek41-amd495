#!/usr/bin/env python3
"""Stop one verified benchmark process if its reserved host memory is lost."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time
from owned_benchmark_status import benchmark_record_terminal

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pid", type=int, required=True)
parser.add_argument("--exe", type=Path, required=True)
parser.add_argument("--request-record", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--minimum-available-gib", type=float, default=15.4)
parser.add_argument("--seconds", type=int, default=600)
args = parser.parse_args()
if args.pid <= 1 or not 1 <= args.seconds <= 600:
    parser.error("valid owned PID and a 1..600 second deadline required")
if not math.isfinite(args.minimum_available_gib) or args.minimum_available_gib <= 0 or args.output.exists():
    parser.error("positive memory reserve and a new output path required")
expected = str(args.exe.resolve(strict=True))


def identity():
    try:
        proc = Path(f"/proc/{args.pid}")
        # starttime is field22, or index19 after the parenthesized comm field.
        return os.readlink(proc / "exe"), (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


pidfd = os.pidfd_open(args.pid)
original = identity()
if original is None or original[0] != expected:
    parser.error("PID does not identify the expected benchmark executable")
deadline = time.monotonic() + args.seconds
minimum = None
low = 0
signals = []
reason = "watchdog_deadline"
while time.monotonic() < deadline:
    if identity() != original:
        reason = "server_terminal"
        break
    if benchmark_record_terminal(args.request_record):
        reason = "benchmark_terminal"
        break
    values = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(line.split()[1] for line in values if line.startswith("MemAvailable:"))) / 1024**2
    minimum = available if minimum is None else min(minimum, available)
    low = low + 1 if available < args.minimum_available_gib else 0
    if low >= 2:
        reason = "combined_mtp_and_host_reserve_shortfall"
        break
    time.sleep(1)

if reason in ("watchdog_deadline", "combined_mtp_and_host_reserve_shortfall") and identity() == original:
    try:
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        signals.append("SIGTERM")
    except ProcessLookupError:
        pass
    for _ in range(20):
        if identity() != original:
            break
        time.sleep(1)
    if identity() == original:
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            signals.append("SIGKILL")
        except ProcessLookupError:
            pass

report = {
    "pid": args.pid,
    "exe": expected,
    "start_ticks": original[1],
    "guard_available_gib": args.minimum_available_gib,
    "minimum_observed_available_gib": minimum,
    "reason": reason,
    "signals_sent": signals,
    "finished_at": time.time(),
}
with args.output.open("x") as output:
    json.dump(report, output, indent=2)
    output.write("\n")
print(json.dumps(report), flush=True)
os.close(pidfd)
