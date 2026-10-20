"""Owning-thread integration of pressure policy and actual expert eviction."""

from dataclasses import asdict
import time
import torch
from ds41_pressure import BudgetPolicy, Decision, LinuxMemory
from ds41_mapped_weights import locked_payload_stats


class MemoryPressureError(RuntimeError):
    status_code = 503


class MemoryController:
    def __init__(
        self, runtime, *, policy=None, probe=None, interval=1, workspace_reserve=2 << 30
    ):
        if interval <= 0 or workspace_reserve < 0:
            raise ValueError("invalid memory controller limits")
        self.runtime = runtime
        self.probe = probe or LinuxMemory()
        self.policy = policy or BudgetPolicy(
            ceiling=runtime.pool.budget, floor=min(64 << 20, runtime.pool.budget)
        )
        self.interval = interval
        self.workspace_reserve = workspace_reserve
        self.next_poll = 0
        self.last = None
        self.cpu_ceiling = runtime.pool.cpu.stats()["budget_bytes"]
        self.cpu_reduced = False

    def _request_state_stats(self):
        state = getattr(self.runtime, "_contexts", None)
        return state.stats() if hasattr(state, "stats") else None

    def _expert_vendor_stats(self):
        executor = getattr(self.runtime.pool, "transient_fp4", None)
        return None if executor is None else executor.stats()

    def _dense_vendor_stats(self):
        cache = getattr(self.runtime, "dense_vendor", None)
        return None if cache is None else cache.stats()

    def _grouped_decode_stats(self):
        cache = getattr(self.runtime, "grouped_decode", None)
        return None if cache is None else cache.stats()

    def _engram_prefetch_stats(self):
        prefetch = getattr(self.runtime, "engram_prefetch", None)
        return None if prefetch is None else prefetch.stats()

    def _derived_caches(self):
        return [
            cache
            for cache in (
                getattr(self.runtime, "dense_vendor", None),
                getattr(self.runtime, "grouped_decode", None),
            )
            if cache is not None
        ]

    def tick(self, *, upcoming=0, force=False):
        now = time.monotonic()
        if not force and now < self.next_poll:
            return self.last
        self.next_poll = now + self.interval
        pool = self.runtime.pool
        stats = pool.stats()
        with torch.cuda.device(self.runtime.device):
            free, _ = torch.cuda.mem_get_info()
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            executor = getattr(pool, "transient_fp4", None)
            if executor is not None:
                upcoming += executor.budget
            try:
                sample = self.probe.sample(
                    gpu_free=free, gpu_allocator_unused=max(0, reserved - allocated)
                )
            except (OSError, ValueError, RuntimeError) as exc:
                # Missing telemetry is not proof of headroom. Preserve active
                # contexts/expert precision, pause new work and stop prefetch.
                transitions = getattr(self.runtime, "precision_transitions", None)
                if transitions is not None:
                    transitions.pause(reason="pressure")
                samples = getattr(self.runtime, "sample_bank", None)
                if samples is not None:
                    samples.pause(clear=True, reason="pressure")
                staged = getattr(self.runtime, "sample_transactions", None)
                if staged is not None:
                    staged.clear_pending()
                if executor is not None:
                    executor.allow_admission = False
                pool.set_prefetch_enabled(False)
                for cache in self._derived_caches():
                    cache.set_admission(False, reclaim=True)
                prefetch = getattr(self.runtime, "engram_prefetch", None)
                if prefetch is not None:
                    prefetch.set_admission(False, reclaim=True)
                pool.collect(reclaim=True)
                self.policy.last_pressure = now
                self.last = dict(
                    sample=None,
                    decision=asdict(
                        Decision(
                            stats["budget_bytes"],
                            False,
                            False,
                            True,
                            "telemetry_unavailable",
                        )
                    ),
                    error=str(exc),
                    pinned_host=locked_payload_stats(),
                    pool=pool.stats(),
                    cpu_cache=pool.cpu.stats(),
                    samples=None if samples is None else samples.stats(),
                    request_state=self._request_state_stats(),
                    dense_vendor=self._dense_vendor_stats(),
                    grouped_decode=self._grouped_decode_stats(),
                    expert_vendor=self._expert_vendor_stats(),
                    engram_prefetch=self._engram_prefetch_stats(),
                    torch_allocated_bytes=torch.cuda.memory_allocated(),
                    torch_reserved_bytes=torch.cuda.memory_reserved(),
                )
                return self.last
            decision = self.policy.decide(
                sample,
                resident=stats["resident_payload_bytes"]
                + stats["reserved_payload_bytes"],
                current_budget=stats["budget_bytes"],
                upcoming=upcoming,
                now=now,
            )
            if executor is not None:
                executor.allow_admission = (
                    decision.allow_admission and not decision.pressured
                )
            for cache in self._derived_caches():
                cache.set_admission(
                    # Derived dense weights serve current requests and use GPU
                    # compute, not background checkpoint IO. IO contention
                    # alone must not force slow reference prefill kernels.
                    decision.allow_admission and not decision.pressured,
                    reclaim=decision.pressured,
                )
            prefetch = getattr(self.runtime, "engram_prefetch", None)
            if prefetch is not None:
                prefetch.set_admission(
                    decision.allow_background and not decision.pressured,
                    reclaim=decision.pressured,
                )
            transitions = getattr(self.runtime, "precision_transitions", None)
            if transitions is not None:
                if decision.allow_background:
                    transitions.resume(reason="pressure")
                else:
                    transitions.pause(reason="pressure")
            samples = getattr(self.runtime, "sample_bank", None)
            if samples is not None:
                # Capturing accepted inputs does not issue disk IO. Pausing it
                # for IO-only contention can starve the adaptive policy of all
                # observations while ordinary demand streaming keeps running.
                if decision.allow_admission and not decision.pressured:
                    samples.resume(reason="pressure")
                else:
                    samples.pause(clear=decision.pressured, reason="pressure")
                    staged = getattr(self.runtime, "sample_transactions", None)
                    if staged is not None:
                        staged.clear_pending()
            if decision.reason == "io_pressure" and decision.allow_admission:
                # These reads are for experts already selected by the current
                # layer, not idle quantization or guessed future routes. Keep
                # a small pipeline rather than serializing every demand miss.
                pool.set_prefetch_enabled(True, limit=min(2, pool.prefetch_limit))
            else:
                pool.set_prefetch_enabled(decision.allow_background)
            pressure_handler = getattr(pool, "handle_memory_pressure", None)
            if pressure_handler is not None:
                pressure_handler(severe=decision.severe, target_bytes=decision.budget)
            changed = decision.budget != stats["budget_bytes"]
            if changed:
                pool.set_budget(
                    decision.budget, reclaim=decision.budget < stats["budget_bytes"]
                )
            else:
                pool.collect(reclaim=decision.pressured)
            cpu_budget = (
                min(self.cpu_ceiling, 64 << 20)
                if not decision.allow_background
                else self.cpu_ceiling
            )
            if self.cpu_reduced != (cpu_budget < self.cpu_ceiling):
                pool.cpu.set_budget(cpu_budget)
                self.cpu_reduced = cpu_budget < self.cpu_ceiling
            self.last = dict(
                sample=asdict(sample),
                decision=asdict(decision),
                pinned_host=locked_payload_stats(),
                pool=pool.stats(),
                torch_allocated_bytes=torch.cuda.memory_allocated(),
                torch_reserved_bytes=torch.cuda.memory_reserved(),
                cpu_cache=pool.cpu.stats(),
                samples=None if samples is None else samples.stats(),
                request_state=self._request_state_stats(),
                dense_vendor=self._dense_vendor_stats(),
                grouped_decode=self._grouped_decode_stats(),
                expert_vendor=self._expert_vendor_stats(),
                engram_prefetch=self._engram_prefetch_stats(),
            )
        return self.last

    def admit(self):
        from ds41_routed_workspace import runtime_routed_workspace

        workspace = max(self.workspace_reserve, runtime_routed_workspace(self.runtime))
        prefetch = getattr(self.runtime, "engram_prefetch", None)
        if prefetch is not None:
            workspace += prefetch.budget
        upcoming = self.runtime._contexts.bytes_per_context + workspace
        result = self.tick(upcoming=upcoming, force=True)
        if not result["decision"]["allow_admission"]:
            raise MemoryPressureError("memory pressure: new request admission paused")
