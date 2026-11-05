#!/usr/bin/env python3
"""Read-only process scheduling and GPU sysfs samples; no device API calls."""
import argparse
import json
import pathlib
import time


def process_identity(proc):
    # Field 22, after the parenthesized comm and fields 3..21.
    return proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=3600.0)
    args = parser.parse_args()
    if args.interval < 0.1 or args.duration <= 0:
        parser.error("interval must be >=0.1 seconds and duration positive")
    proc = pathlib.Path("/proc") / str(args.pid)
    identity = process_identity(proc)
    paths = []
    for device in pathlib.Path("/sys/class/drm").glob("card[0-9]*/device"):
        for pattern in ("hwmon/hwmon*/power1_average", "hwmon/hwmon*/freq1_input",
                        "hwmon/hwmon*/temp1_input", "gpu_busy_percent",
                        "power_dpm_force_performance_level"):
            paths.extend(device.glob(pattern))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    with args.output.open("x") as output:
        while time.monotonic() - begin < args.duration:
            try:
                if process_identity(proc) != identity:
                    break
            except (OSError, IndexError):
                break
            record = {"monotonic_ns": time.monotonic_ns(),
                      "realtime_ns": time.time_ns(), "pid": args.pid,
                      "starttime_ticks": identity, "sysfs": {}, "threads": [],
                      "errors": []}
            for path in paths:
                try:
                    record["sysfs"][str(path)] = path.read_text().strip()
                except OSError as error:
                    record["errors"].append(str(path) + ": " + str(error))
            try:
                for task in proc.joinpath("task").iterdir():
                    try:
                        sched = [int(x) for x in task.joinpath("schedstat").read_text().split()]
                        record["threads"].append({"tid": int(task.name),
                            "runtime_ns": sched[0], "runqueue_wait_ns": sched[1],
                            "timeslices": sched[2],
                            "wchan": task.joinpath("wchan").read_text().strip()})
                    except (OSError, IndexError):
                        pass  # Short-lived workers can retire between reads.
            except OSError:
                break
            output.write(json.dumps(record) + "\n")
            output.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
