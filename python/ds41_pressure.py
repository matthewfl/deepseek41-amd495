"""Linux memory telemetry and deterministic expert-cache budget policy.

No root writes, cgroup creation or kernel reclaim requests. Cache payload is
added back to observed free headroom before computing its replacement budget;
otherwise growing our own cache would cause feedback oscillation.
"""

from dataclasses import dataclass
from pathlib import Path
import time


@dataclass(frozen=True)
class MemorySample:
    available: int
    memory_some_avg10: float = 0
    memory_full_avg10: float = 0
    io_some_avg10: float = 0
    cgroup_headroom: int | None = None
    gpu_free: int | None = None
    gpu_allocator_unused: int = 0
    process_locked: int = 0
    process_swap: int = 0
    cgroup_high_events: int = 0
    cgroup_oom_events: int = 0


@dataclass(frozen=True)
class Decision:
    budget: int
    allow_admission: bool
    allow_background: bool
    pressured: bool
    reason: str
    severe: bool = False


def psi(text):
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        values = dict(item.split("=", 1) for item in fields[1:])
        result[fields[0]] = float(values["avg10"])
    return result


class LinuxMemory:
    def __init__(self, *, proc=Path("/proc"), cgroup=Path("/sys/fs/cgroup")):
        self.proc, self.cgroup = Path(proc), Path(cgroup)

    def sample(self, **gpu):
        fields = {}
        for line in (self.proc / "meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key == "MemAvailable":
                fields[key] = int(value.split()[0]) * 1024
        if "MemAvailable" not in fields:
            raise RuntimeError("MemAvailable is unavailable")

        def pressure(kind):
            try:
                return psi((self.proc / "pressure" / kind).read_text())
            except FileNotFoundError:
                return {}

        memory, io = pressure("memory"), pressure("io")
        headrooms = []
        high_events = oom_events = 0
        try:
            membership = (self.proc / "self/cgroup").read_text().splitlines()
            relative = next(line[3:] for line in membership if line.startswith("0::"))
            candidate = (self.cgroup / relative.lstrip("/")).resolve()
            root = self.cgroup.resolve()
            if not candidate.is_relative_to(root):
                raise RuntimeError("invalid cgroup path")
            # Parent limits apply too; leaf memory.max=max does not prove no limit.
            while True:
                try:
                    cg_pressure = psi((candidate / "memory.pressure").read_text())
                    for key, value in cg_pressure.items():
                        memory[key] = max(memory.get(key, 0), value)
                except FileNotFoundError:
                    pass
                try:
                    events = dict(
                        line.split()
                        for line in (candidate / "memory.events")
                        .read_text()
                        .splitlines()
                    )
                    high_events += int(events.get("high", 0))
                    oom_events += int(events.get("oom", 0)) + int(
                        events.get("oom_kill", 0)
                    )
                except FileNotFoundError:
                    pass
                try:
                    current = int((candidate / "memory.current").read_text())
                    for name in ("memory.max", "memory.high"):
                        limit = (candidate / name).read_text().strip()
                        if limit != "max":
                            headrooms.append(max(0, int(limit) - current))
                except FileNotFoundError:
                    pass
                if candidate == root:
                    break
                candidate = candidate.parent
        except (FileNotFoundError, StopIteration):
            pass
        process = {}
        try:
            for line in (self.proc / "self/status").read_text().splitlines():
                key, value = line.split(":", 1)
                if key in ("VmLck", "VmSwap"):
                    process[key] = int(value.split()[0]) * 1024
        except FileNotFoundError:
            pass
        return MemorySample(
            fields["MemAvailable"],
            memory.get("some", 0),
            memory.get("full", 0),
            io.get("some", 0),
            min(headrooms) if headrooms else None,
            process_locked=process.get("VmLck", 0),
            process_swap=process.get("VmSwap", 0),
            cgroup_high_events=high_events,
            cgroup_oom_events=oom_events,
            **gpu
        )


class BudgetPolicy:
    def __init__(
        self,
        *,
        ceiling,
        floor=64 << 20,
        system_reserve=8 << 30,
        gpu_reserve=2 << 30,
        quiet_seconds=30,
        growth_per_second=1 << 30
    ):
        if (
            not 0 <= floor <= ceiling
            or min(system_reserve, gpu_reserve, quiet_seconds, growth_per_second) < 0
        ):
            raise ValueError("invalid pressure policy limits")
        self.ceiling, self.floor = ceiling, floor
        self.system_reserve, self.gpu_reserve = system_reserve, gpu_reserve
        self.quiet_seconds, self.growth = quiet_seconds, growth_per_second
        self.last_pressure = None
        self.last_time = None
        self.last_cgroup_events = None

    def decide(self, sample, *, resident, current_budget, upcoming=0, now=None):
        now = time.monotonic() if now is None else now
        if min(resident, current_budget, upcoming) < 0:
            raise ValueError("negative memory accounting")
        if self.last_time is not None and now < self.last_time:
            raise ValueError("clock moved backwards")
        elapsed = 0 if self.last_time is None else now - self.last_time
        self.last_time = now
        host_spare = sample.available - self.system_reserve
        spare = host_spare - upcoming
        if sample.cgroup_headroom is not None:
            host_spare = min(host_spare, sample.cgroup_headroom - self.gpu_reserve)
            spare = min(spare, sample.cgroup_headroom - self.gpu_reserve - upcoming)
        if sample.gpu_free is not None:
            spare = min(
                spare,
                sample.gpu_free
                + sample.gpu_allocator_unused
                - self.gpu_reserve
                - upcoming,
            )
        events = (sample.cgroup_high_events, sample.cgroup_oom_events)
        previous_events = self.last_cgroup_events
        self.last_cgroup_events = events
        new_high = previous_events is not None and events[0] > previous_events[0]
        new_oom = previous_events is not None and events[1] > previous_events[1]
        # GPU placement exhaustion or an oversized prospective request must
        # stop admission, not grant permission to discard baseline coverage.
        severe = host_spare < 0 or sample.memory_full_avg10 >= 1 or new_oom
        pressure = severe or spare < 0 or sample.memory_some_avg10 >= 5 or new_high
        io_pressure = sample.io_some_avg10 >= 10
        desired = min(self.ceiling, max(self.floor, resident + spare))
        if pressure:
            new_episode = (
                self.last_pressure is None
                or now - self.last_pressure >= self.quiet_seconds
            )
            self.last_pressure = now
            if spare >= 0:
                # PSI averages persist across polls: repeated geometric cuts
                # would turn one stall episode into cache collapse. Physical
                # deficits still use resident+spare on every observation.
                cap = current_budget * 3 // 4 if new_episode else current_budget
                desired = min(desired, max(self.floor, cap))
            budget = min(current_budget, desired)
            return Decision(budget, False, False, True, "memory_pressure", severe)
        quiet = (
            self.last_pressure is None or now - self.last_pressure >= self.quiet_seconds
        )
        if desired < current_budget:
            budget = desired
        elif quiet:
            budget = min(desired, current_budget + int(self.growth * elapsed))
        else:
            budget = current_budget
        return Decision(
            budget,
            quiet,
            quiet and not io_pressure,
            False,
            "io_pressure" if io_pressure else ("quiet" if quiet else "recovery_hold"),
        )
