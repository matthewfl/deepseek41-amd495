"""Owning-thread target adapter for the serving scheduler (greedy text mode)."""

from collections import deque
from dataclasses import dataclass, field
import torch
from ds41_model import TargetRuntime
from ds41_memory_controller import MemoryController
from ds41_speculation import verify_batched_greedy


@dataclass
class Sequence:
    context: int
    ids: torch.Tensor
    position: int = 0
    remaining: int = 0
    hidden: torch.Tensor | None = None
    pending: deque = field(default_factory=deque)


class TargetBackend:
    def __init__(
        self, catalog, *, memory_controller=True, speculation=False, **runtime_options
    ):
        if type(speculation) is not bool:
            raise ValueError("speculation must be boolean")
        if speculation:
            if runtime_options.get("compiled_math", False):
                raise ValueError("speculation currently requires eager control math")
            runtime_options["mtp"] = True
        self.idle_calibration = None
        self.idle_service = None
        self.speculation = speculation
        self.generation = dict(
            draft_blocks=0, accepted_draft=0, verification_positions=0
        )
        self.runtime = TargetRuntime(catalog, **runtime_options)
        self.memory = MemoryController(self.runtime) if memory_controller else None

    def enable_idle_calibration(
        self,
        root,
        *,
        publish_refinements=False,
        assign_initial_tiers=False,
        tier_min_residence=60,
    ):
        """Own idle work, optional native upgrades and opt-in compact refinements."""
        if type(publish_refinements) is not bool:
            raise ValueError("refinement publication must be boolean")
        if type(assign_initial_tiers) is not bool or (
            assign_initial_tiers and self.runtime.retention_policy is None
        ):
            raise ValueError("initial tier assignment requires retention")
        if self.idle_calibration is not None:
            raise RuntimeError("idle calibration already configured")
        if self.runtime.sample_bank is None or self.runtime.pool.sidecars is not None:
            raise ValueError(
                "idle setup requires sampling and an unconfigured sidecar store"
            )
        from ds41_quantization_service import QuantizationService
        from ds41_calibration import ExpertCalibration
        from ds41_idle import IdleCalibration

        service = QuantizationService(self.runtime.checkpoint, root)
        try:
            calibration = ExpertCalibration(
                self.runtime.pool, service, self.runtime.sample_bank
            )
            controller = IdleCalibration(
                calibration,
                self.runtime.precision_manifest,
                report_path=service.store.root / "idle-latest-evaluation.json",
            )
        except BaseException:
            service.close()
            raise
        self.runtime.pool.sidecars = service.store
        self.idle_service, self.idle_calibration = service, controller
        if self.runtime.retention_policy is not None:
            self.runtime.enable_native_promotions(
                quality_estimator=controller.estimated_error,
                min_residence_seconds=tier_min_residence if assign_initial_tiers else 0,
            )
        callbacks = []
        if publish_refinements:
            self.runtime.enable_local_refinements(limits=calibration.limits)
            callbacks.append(self.runtime.local_refinements.consider)
        if assign_initial_tiers:
            self.runtime.enable_local_initial_tiers(
                limits=calibration.limits, min_residence_seconds=tier_min_residence
            )
            callbacks.append(self.runtime.local_initial_tiers.consider)
        if callbacks:

            def on_evaluation(report):
                for consider in callbacks:
                    consider(report)

            controller.on_evaluation = on_evaluation

    def background(self, *, idle):
        controller = getattr(self, "idle_calibration", None)
        if controller is not None:
            decision = self.memory.last if self.memory is not None else None
            allowed = self.memory is None or bool(
                decision and decision.get("decision", {}).get("allow_background", False)
            )
            controller.tick(idle=idle, allow_background=allowed)
            if idle:
                self.runtime.poll_idle_precision()
                initial = getattr(self.runtime, "local_initial_tiers", None)
                if initial is not None and allowed:
                    initial.tick()

    def maintenance(self):
        result = dict(self.memory.tick() or {}) if self.memory is not None else {}
        result["generation"] = dict(
            mode="native_mtp_greedy" if self.speculation else "target_greedy",
            **self.generation,
        )
        native_control = bool(getattr(self.runtime, "deterministic_math", False))
        result["native_linear_kernel"] = getattr(
            self.runtime, "native_linear_kernel", "reference"
        )
        native_stats = getattr(self.runtime, "native_kernel_stats", None)
        if native_stats is not None:
            result["native_operators"] = native_stats()
        hc = getattr(self.runtime, "hc_projection", None)
        result["hc_projection"] = hc.stats() if hc is not None else dict(mode="source")
        result["routing"] = dict(
            stable_ties=native_control
            or bool(getattr(self.runtime, "stable_routing", False)),
            projection="native_bf16_f32" if native_control else "source_f32",
            normalization="pairwise" if native_control else "source_sum",
        )
        router = getattr(self.runtime, "router_projection", None)
        if router is not None:
            result["routing"]["projection"] = router.identity["mode"]
        journal = getattr(self.runtime, "route_journal", None)
        if journal is not None:
            result["routes"] = journal.stats()
        staged = getattr(self.runtime, "sample_transactions", None)
        if staged is not None:
            result["sample_transactions"] = staged.stats()
        promotions = getattr(self.runtime, "native_promotions", None)
        if promotions is not None:
            result["native_promotions"] = promotions.stats()
        refinements = getattr(self.runtime, "local_refinements", None)
        if refinements is not None:
            result["local_refinements"] = refinements.stats()
        initial = getattr(self.runtime, "local_initial_tiers", None)
        if initial is not None:
            result["local_initial_tiers"] = initial.stats()
        transitions = getattr(self.runtime, "precision_transitions", None)
        if transitions is not None:
            result["precision_transitions"] = transitions.stats()
            result["precision_epoch"] = self.runtime.precision_manifest.snapshot().epoch
        retention = getattr(self.runtime, "retention_policy", None)
        if retention is not None:
            result["retention"] = retention.stats()
        controller = getattr(self, "idle_calibration", None)
        if controller is not None:
            result["idle_calibration"] = controller.stats()
        return result

    def begin(self, prompt, max_tokens):
        runtime = self.runtime
        ids = runtime.tokenizer.encode(prompt, add_special_tokens=True)
        if not ids or len(ids) + max_tokens > runtime.args.max_seq_len:
            raise ValueError("prompt and requested output exceed the context limit")
        # Prepare input before acquiring a context, so allocation errors leak none.
        if self.memory is not None:
            self.memory.admit()
        tensor = torch.tensor([ids], device=f"cuda:{runtime.device}", dtype=torch.int64)
        key = runtime.create_context()
        return Sequence(key, tensor, remaining=max_tokens), len(ids)

    def step(self, sequence):
        runtime = self.runtime
        runtime.activate_context(sequence.context)
        eos = runtime.tokenizer.eos_token_id
        if sequence.remaining < 1:
            raise ValueError("sequence output budget exhausted")
        if sequence.pending:
            token_id = sequence.pending.popleft()
        elif (
            self.speculation
            and sequence.hidden is not None
            and runtime.position + runtime.args.dspark_block_size
            <= runtime.args.max_seq_len
        ):
            proposals, _, _ = runtime.draft(sequence.ids, sequence.hidden)
            block = verify_batched_greedy(
                runtime,
                sequence.ids,
                sequence.hidden,
                proposals,
                max_tokens=sequence.remaining,
                eos_id=eos,
            )
            self.generation["draft_blocks"] += 1
            self.generation["accepted_draft"] += block.accepted_draft
            self.generation["verification_positions"] += block.target_steps
            sequence.position = runtime.position
            sequence.ids = block.next_token.reshape(1, 1)
            sequence.hidden = block.last_hidden
            sequence.pending.extend(block.tokens)
            token_id = sequence.pending.popleft()
        else:
            start = sequence.position
            token, _, hidden = runtime.forward(sequence.ids, start)
            sequence.position += sequence.ids.shape[1]
            sequence.ids = token.reshape(1, 1)
            token_id = int(token.item())
            if self.speculation and token_id != eos and sequence.remaining > 1:
                tail = start == 0 and hidden.shape[1] != sequence.position
                runtime.seed_draft(hidden, start, initial_tail=tail)
                sequence.hidden = hidden[:, -1:].contiguous()
        sequence.remaining -= 1
        return token_id, token_id == eos

    def release(self, sequence):
        self.runtime.activate_context(0)
        self.runtime.release_context(sequence.context)
        sequence.pending.clear()
        sequence.hidden = None

    def close(self):
        if getattr(self, "idle_calibration", None) is not None:
            self.idle_calibration.close()
        if getattr(self, "idle_service", None) is not None:
            self.idle_service.close()
        self.runtime.close()
