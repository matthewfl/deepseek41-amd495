"""Owning-thread target adapter for the serving scheduler (greedy text mode)."""

from dataclasses import dataclass
import torch
from ds41_model import TargetRuntime
from ds41_memory_controller import MemoryController


@dataclass
class Sequence:
    context: int
    ids: torch.Tensor
    position: int = 0


class TargetBackend:
    def __init__(self, catalog, *, memory_controller=True, **runtime_options):
        self.runtime = TargetRuntime(catalog, **runtime_options)
        self.memory = MemoryController(self.runtime) if memory_controller else None

    def maintenance(self):
        return self.memory.tick() if self.memory is not None else None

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
        return Sequence(key, tensor), len(ids)

    def step(self, sequence):
        runtime = self.runtime
        runtime.activate_context(sequence.context)
        token, _, _ = runtime.forward(sequence.ids, sequence.position)
        sequence.position += sequence.ids.shape[1]
        sequence.ids = token.reshape(1, 1)
        token_id = int(token.item())
        return token_id, token_id == runtime.tokenizer.eos_token_id

    def release(self, sequence):
        self.runtime.activate_context(0)
        self.runtime.release_context(sequence.context)

    def close(self):
        self.runtime.close()
