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
        self.speculation = speculation
        self.generation = dict(
            draft_blocks=0, accepted_draft=0, verification_positions=0
        )
        self.runtime = TargetRuntime(catalog, **runtime_options)
        self.memory = MemoryController(self.runtime) if memory_controller else None

    def maintenance(self):
        result = dict(self.memory.tick() or {}) if self.memory is not None else {}
        result["generation"] = dict(
            mode="native_mtp_greedy" if self.speculation else "target_greedy",
            **self.generation,
        )
        journal = getattr(self.runtime, "route_journal", None)
        if journal is not None:
            result["routes"] = journal.stats()
        staged = getattr(self.runtime, "sample_transactions", None)
        if staged is not None:
            result["sample_transactions"] = staged.stats()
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
                runtime.seed_draft(hidden, start)
                sequence.hidden = hidden[:, -1:].contiguous()
        sequence.remaining -= 1
        return token_id, token_id == eos

    def release(self, sequence):
        self.runtime.activate_context(0)
        self.runtime.release_context(sequence.context)
        sequence.pending.clear()
        sequence.hidden = None

    def close(self):
        self.runtime.close()
