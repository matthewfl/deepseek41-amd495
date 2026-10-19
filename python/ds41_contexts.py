"""Budgeted independent request buffers; model weights stay shared.

The caller serializes activation and GPU submission on one owning stream.
Switching rebinds module buffers, without copying whole KV caches per token.
"""

from dataclasses import dataclass, field
import uuid
import torch


@dataclass
class RequestContext:
    buffers: tuple
    position: int = 0
    failed: bool = False
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)


class ContextBank:
    def __init__(self, slots, *, budget):
        # slots: (owning module, buffer name, immutable initial-value template)
        self.slots = tuple(slots)
        self.bytes_per_context = sum(
            v.numel() * v.element_size() for _, _, v in self.slots
        )
        if budget < self.bytes_per_context:
            raise MemoryError("request-state budget cannot admit default context")
        self.budget = budget
        self.contexts = {
            0: RequestContext(tuple(getattr(m, n) for m, n, _ in self.slots))
        }
        self.active = 0
        self.next_id = 1

    def create(self):
        if (len(self.contexts) + 1) * self.bytes_per_context > self.budget:
            raise MemoryError("request-state budget exhausted")
        # Publication follows complete allocation; a failed clone admits nothing.
        buffers = tuple(initial.clone() for _, _, initial in self.slots)
        key = self.next_id
        self.next_id += 1
        self.contexts[key] = RequestContext(buffers)
        return key

    def activate(self, key):
        context = self.contexts[key]
        for module, name, _ in self.slots:
            previous = getattr(module, name)
            if previous.device.type == "cuda":
                previous.record_stream(torch.cuda.current_stream(previous.device))
        for (module, name, _), value in zip(self.slots, context.buffers):
            setattr(module, name, value)
        self.active = key
        return context

    def reset(self):
        context = self.contexts[self.active]
        for value, (_, _, initial) in zip(context.buffers, self.slots):
            value.copy_(initial)
        context.position = 0
        context.failed = False
        context.request_id = uuid.uuid4().hex

    def release(self, key):
        if key == 0:
            raise ValueError("default context cannot be released")
        if key == self.active:
            raise RuntimeError("activate another context before release")
        del self.contexts[key]

    def close(self):
        self.contexts.clear()
        self.slots = ()
