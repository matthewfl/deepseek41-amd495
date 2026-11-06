#!/usr/bin/env python3
"""Offline v3.0 power/counter census; no control writes or GPU execution."""
import argparse
import json
import statistics
import struct
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("artifact", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
samples = [json.loads(s) for s in (a.artifact / "metrics.jsonl").read_text().splitlines()]
phases = json.loads((a.artifact / "analysis.json").read_text())["phases"]
# Offsets independently checked against the 264-byte Linux v3.0 ABI and
# retained offset audit. Power units are firmware-documented mW.
power = {"socket": 112, "apu": 120, "gfx": 124, "all_core": 132}
counter = dict(zip(("prochot", "spl", "fppt", "sppt", "thm_core", "thm_gfx", "thm_soc"),
                   range(228, 256, 4)))
for s in samples:
    raw = bytes.fromhex(s["raw_hex"])
    assert len(raw) == 264 and struct.unpack_from("<HBB", raw) == (264, 3, 0)
    s["raw"] = raw

result = {"scope": "Filtered firmware power and raw throttle-counter observations; not energy integration or causal attribution",
          "counter_units": "Firmware header says PM_TIMER cycles; no conversion to residency percent",
          "phases": {}}
for name, phase in phases.items():
    ss = [s for s in samples if phase["phase_begin_ns"] + 2_000_000_000 <= s["mono_begin_ns"]
          and s["mono_end_ns"] <= phase["phase_end_ns"]]
    assert len(ss) >= 2
    r = {"samples": len(ss), "power_mean_W": {}, "throttle_counters": {}}
    for field, offset in power.items():
        values = [struct.unpack_from("<I", s["raw"], offset)[0] for s in ss]
        r["power_mean_W"][field] = None if 0xffffffff in values else statistics.mean(values) / 1000
    for field, offset in counter.items():
        first, last = (struct.unpack_from("<I", s["raw"], offset)[0] for s in (ss[0], ss[-1]))
        r["throttle_counters"][field] = {"first": first, "last": last,
            "delta_mod32": None if first == last == 0xffffffff else (last - first) & 0xffffffff}
    result["phases"][name] = r
a.output.write_text(json.dumps(result, indent=2) + "\n")
print(a.output)
