"""Deterministic pressure policy and synthetic Linux telemetry fixtures."""

import tempfile
from pathlib import Path
import unittest
from ds41_pressure import BudgetPolicy, LinuxMemory, MemorySample, psi

G = 1 << 30


class PressureTests(unittest.TestCase):
    def policy(self):
        return BudgetPolicy(
            ceiling=100 * G,
            floor=G,
            system_reserve=8 * G,
            gpu_reserve=2 * G,
            quiet_seconds=10,
            growth_per_second=G,
        )

    def test_own_allocations_do_not_oscillate(self):
        policy = self.policy()
        first = policy.decide(
            MemorySample(80 * G), resident=20 * G, current_budget=90 * G, now=0
        )
        second = policy.decide(
            MemorySample(60 * G), resident=40 * G, current_budget=first.budget, now=1
        )
        self.assertEqual(first.budget, 90 * G)
        self.assertEqual(second.budget, 91 * G)
        self.assertTrue(second.allow_admission)

    def test_fast_shrink_and_slow_recovery(self):
        policy = self.policy()
        bad = policy.decide(
            MemorySample(3 * G), resident=40 * G, current_budget=80 * G, now=0
        )
        self.assertEqual(bad.budget, 35 * G)
        self.assertFalse(bad.allow_admission)
        self.assertFalse(bad.allow_background)
        hold = policy.decide(
            MemorySample(30 * G), resident=35 * G, current_budget=bad.budget, now=5
        )
        self.assertEqual(hold.budget, bad.budget)
        self.assertFalse(hold.allow_admission)
        recover = policy.decide(
            MemorySample(30 * G), resident=35 * G, current_budget=hold.budget, now=10
        )
        self.assertEqual(recover.budget, 40 * G)
        self.assertTrue(recover.allow_admission)

    def test_gpu_cgroup_and_upcoming_reservations(self):
        policy = self.policy()
        sample = MemorySample(
            100 * G, cgroup_headroom=10 * G, gpu_free=4 * G, gpu_allocator_unused=G
        )
        result = policy.decide(
            sample, resident=40 * G, current_budget=80 * G, upcoming=5 * G, now=0
        )
        self.assertEqual(result.budget, 38 * G)
        self.assertTrue(result.pressured)
        self.assertGreaterEqual(result.budget, policy.floor)

    def test_psi_shrinks_and_io_only_pauses_background(self):
        policy = self.policy()
        result = policy.decide(
            MemorySample(100 * G, memory_full_avg10=2),
            resident=40 * G,
            current_budget=80 * G,
            now=0,
        )
        self.assertEqual(result.budget, 60 * G)
        io = self.policy().decide(
            MemorySample(100 * G, io_some_avg10=20),
            resident=40 * G,
            current_budget=80 * G,
            now=0,
        )
        self.assertTrue(io.allow_admission)
        self.assertFalse(io.allow_background)
        self.assertFalse(io.pressured)

    def test_one_psi_cut_per_episode_but_deficits_still_shrink(self):
        policy = self.policy()
        first = policy.decide(
            MemorySample(100 * G, memory_full_avg10=2),
            resident=40 * G,
            current_budget=80 * G,
            now=0,
        )
        repeat = policy.decide(
            MemorySample(100 * G, memory_full_avg10=2),
            resident=40 * G,
            current_budget=first.budget,
            now=1,
        )
        self.assertEqual(repeat.budget, first.budget)
        self.assertFalse(repeat.allow_admission)
        deficit = policy.decide(
            MemorySample(3 * G, memory_full_avg10=2),
            resident=40 * G,
            current_budget=repeat.budget,
            now=2,
        )
        self.assertEqual(deficit.budget, 35 * G)
        next_episode = policy.decide(
            MemorySample(100 * G, memory_full_avg10=2),
            resident=35 * G,
            current_budget=deficit.budget,
            now=12,
        )
        self.assertEqual(next_episode.budget, deficit.budget * 3 // 4)

    def test_linux_parent_cgroup_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc, cg = root / "proc", root / "cg"
            (proc / "self").mkdir(parents=True)
            (proc / "pressure").mkdir()
            (cg / "parent/child").mkdir(parents=True)
            (proc / "meminfo").write_text("MemAvailable: 1234 kB\n")
            (proc / "self/cgroup").write_text("0::/parent/child\n")
            (proc / "pressure/memory").write_text(
                "some avg10=2.50 avg60=0 total=4\nfull avg10=0.10 avg60=0 total=1\n"
            )
            for folder, current, maximum, high in [
                (cg / "parent/child", 10, "max", "max"),
                (cg / "parent", 60, "100", "80"),
            ]:
                for name, value in [
                    ("memory.current", current),
                    ("memory.max", maximum),
                    ("memory.high", high),
                ]:
                    (folder / name).write_text(str(value))
            (cg / "parent/child/memory.pressure").write_text(
                "some avg10=7.5 total=8\nfull avg10=0.2 total=1\n"
            )
            (cg / "parent/memory.events").write_text("high 3\noom 2\noom_kill 1\n")
            (proc / "self/status").write_text("VmLck: 64 kB\nVmSwap: 8 kB\n")
            sample = LinuxMemory(proc=proc, cgroup=cg).sample()
            self.assertEqual(sample.available, 1234 * 1024)
            self.assertEqual(sample.cgroup_headroom, 20)
            self.assertEqual(sample.memory_some_avg10, 7.5)
            self.assertEqual(sample.memory_full_avg10, 0.2)
            self.assertEqual(sample.cgroup_high_events, 3)
            self.assertEqual(sample.cgroup_oom_events, 3)
            self.assertEqual(sample.process_locked, 65536)
            self.assertEqual(sample.process_swap, 8192)
            self.assertEqual(sample.io_some_avg10, 0)

    def test_moderate_pressure_preserves_baselines_severe_is_explicit(self):
        moderate = self.policy().decide(
            MemorySample(100 * G, memory_some_avg10=6),
            resident=40 * G,
            current_budget=80 * G,
            now=0,
        )
        self.assertTrue(moderate.pressured)
        self.assertFalse(moderate.severe)
        severe = self.policy().decide(
            MemorySample(3 * G), resident=40 * G, current_budget=80 * G, now=0
        )
        self.assertTrue(severe.severe)
        policy = self.policy()
        policy.decide(
            MemorySample(100 * G, cgroup_oom_events=8),
            resident=40 * G,
            current_budget=80 * G,
            now=0,
        )
        oom = policy.decide(
            MemorySample(100 * G, cgroup_oom_events=9),
            resident=40 * G,
            current_budget=80 * G,
            now=1,
        )
        self.assertTrue(oom.severe)
        unchanged = policy.decide(
            MemorySample(100 * G, cgroup_oom_events=9),
            resident=40 * G,
            current_budget=oom.budget,
            now=2,
        )
        self.assertFalse(unchanged.severe)

    def test_placement_and_prospective_request_do_not_unload_baselines(self):
        for sample, upcoming in (
            (MemorySample(100 * G, gpu_free=0), 0),
            (MemorySample(100 * G), 200 * G),
        ):
            result = self.policy().decide(
                sample,
                resident=40 * G,
                current_budget=80 * G,
                upcoming=upcoming,
                now=0,
            )
            self.assertTrue(result.pressured)
            self.assertFalse(result.allow_admission)
            self.assertFalse(result.allow_background)
            self.assertFalse(result.severe)

    def test_missing_available_fails_and_psi_parser(self):
        self.assertEqual(psi("some avg10=1.2 total=7\n"), {"some": 1.2})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meminfo").write_text("MemFree: 3 kB\n")
            with self.assertRaises(RuntimeError):
                LinuxMemory(proc=root).sample()


if __name__ == "__main__":
    unittest.main()
