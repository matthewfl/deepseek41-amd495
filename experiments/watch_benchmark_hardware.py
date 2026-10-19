"""Read-only clock/power/IO samples for one already-running benchmark process."""

import argparse
import json
from pathlib import Path
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--pid", type=int, required=True)
p.add_argument("--benchmark", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--seconds", type=int, default=1200)
a = p.parse_args()
if a.pid < 1 or not 1 <= a.seconds <= 3600:
    p.error("bounded PID/duration required")
proc = Path("/proc") / str(a.pid)


def process_start():
    # Strip comm, which may contain spaces and parentheses, before reading starttime.
    return (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]


identity = process_start()
device = Path("/sys/class/drm/card0/device")
paths = [
    device / x
    for x in (
        "gpu_busy_percent",
        "mem_busy_percent",
        "pp_dpm_sclk",
        "pp_dpm_mclk",
        "power_dpm_force_performance_level",
    )
]
paths += list(device.glob("hwmon/hwmon*/power1_average"))
paths += list(device.glob("hwmon/hwmon*/power1_input"))
paths += list(device.glob("hwmon/hwmon*/temp1_input"))
started = time.monotonic()
with a.output.open("w") as stream:
    while time.monotonic() - started < a.seconds:
        try:
            if process_start() != identity:
                break
        except FileNotFoundError:
            break
        row = dict(
            unix_time=time.time(),
            elapsed_seconds=time.monotonic() - started,
            pid=a.pid,
            process_start_ticks=identity,
        )
        for path in paths:
            try:
                row[str(path.relative_to(device))] = path.read_text().strip()
            except OSError as error:
                row[str(path.relative_to(device))] = dict(error=str(error))
        try:
            row["process_io"] = {
                key: int(value)
                for key, value in (
                    line.split(":", 1)
                    for line in (proc / "io").read_text().splitlines()
                )
            }
            row["process_status"] = {
                key: value.strip()
                for key, value in (
                    line.split(":", 1)
                    for line in (proc / "status").read_text().splitlines()
                )
                if key in ("State", "VmRSS", "VmSwap", "Threads")
            }
        except FileNotFoundError:
            break
        try:
            report = json.loads(a.benchmark.read_text())
            row["benchmark_status"] = report.get("status")
            row["warmed_experts"] = report.get("warmed_experts")
            row["last_layer"] = (
                report.get("suffix_layers") or report.get("layers") or [{}]
            )[-1].get("layer")
            row["decode_steps"] = report.get("decode_steps")
        except (OSError, ValueError):
            row["benchmark_status"] = "unavailable"
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        time.sleep(2)
