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
    last_precision_epoch: int | None = None
    draft_position: int = 0


@dataclass(frozen=True)
class StateHandle:
    owner: str
    token: int


@dataclass
class SavedState:
    context: int
    request_id: str
    buffers: tuple
    position: int
    failed: bool
    last_precision_epoch: int | None
    draft_position: int
    precision: object


class ContextBank:
    def __init__(self, slots, *, budget, max_checkpoints=32):
        # slots: (owning module, buffer name, immutable initial-value template)
        if type(max_checkpoints) is not int or max_checkpoints < 1:
            raise ValueError("positive checkpoint limit required")
        self.owner = uuid.uuid4().hex
        self.saved = {}
        self.next_checkpoint = 1
        self.max_checkpoints = max_checkpoints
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
        self.peak_contexts = len(self.contexts)
        self.active = 0
        self.next_id = 1

    def create(self):
        if (
            len(self.contexts) + len(self.saved) + 1
        ) * self.bytes_per_context > self.budget:
            raise MemoryError("request-state budget exhausted")
        # Publication follows complete allocation; a failed clone admits nothing.
        buffers = tuple(initial.clone() for _, _, initial in self.slots)
        key = self.next_id
        self.next_id += 1
        self.contexts[key] = RequestContext(buffers)
        self.peak_contexts = max(self.peak_contexts, len(self.contexts))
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
        self._discard_for_context(self.active)
        for value, (_, _, initial) in zip(context.buffers, self.slots):
            value.copy_(initial)
        context.position = 0
        context.failed = False
        context.request_id = uuid.uuid4().hex
        context.last_precision_epoch = None
        context.draft_position = 0

    def save(self, precision=None):
        if (
            len(self.saved) >= self.max_checkpoints
            or (len(self.contexts) + len(self.saved) + 1) * self.bytes_per_context
            > self.budget
        ):
            raise MemoryError("request checkpoint budget exhausted")
        context = self.contexts[self.active]
        buffers = tuple(value.clone() for value in context.buffers)
        handle = StateHandle(self.owner, self.next_checkpoint)
        self.next_checkpoint += 1
        self.saved[handle] = SavedState(
            self.active,
            context.request_id,
            buffers,
            context.position,
            context.failed,
            context.last_precision_epoch,
            context.draft_position,
            precision,
        )
        return handle

    def _valid_saved(self, handle, *, active=True):
        if (
            not isinstance(handle, StateHandle)
            or handle.owner != self.owner
            or handle not in self.saved
        ):
            raise KeyError("invalid/released request checkpoint")
        state = self.saved[handle]
        if (
            state.context not in self.contexts
            or self.contexts[state.context].request_id != state.request_id
        ):
            raise ValueError("checkpoint belongs to another request generation")
        if active and state.context != self.active:
            raise ValueError("activate the checkpoint's context before restoring")
        return state

    def restore(self, handle):
        state = self._valid_saved(handle)
        context = self.contexts[self.active]
        for value, initial in zip(context.buffers, state.buffers):
            value.copy_(initial)
        context.position, context.failed = state.position, state.failed
        context.last_precision_epoch = state.last_precision_epoch
        context.draft_position = state.draft_position
        return state.precision

    def discard(self, handle):
        state = self._valid_saved(handle, active=False)
        for value in state.buffers:
            if value.device.type == "cuda":
                value.record_stream(torch.cuda.current_stream(value.device))
        del self.saved[handle]

    def _discard_for_context(self, key):
        for handle, state in list(self.saved.items()):
            if state.context == key:
                self.discard(handle)

    def stats(self):
        return dict(
            contexts=len(self.contexts),
            peak_contexts=self.peak_contexts,
            checkpoints=len(self.saved),
            bytes_per_context=self.bytes_per_context,
            charged_payload_bytes=(len(self.contexts) + len(self.saved))
            * self.bytes_per_context,
            budget_bytes=self.budget,
        )

    def release(self, key):
        if key == 0:
            raise ValueError("default context cannot be released")
        if key == self.active:
            raise RuntimeError("activate another context before release")
        self._discard_for_context(key)
        del self.contexts[key]

    def close(self):
        for handle in list(self.saved):
            self.discard(handle)
        self.contexts.clear()
        self.slots = ()
