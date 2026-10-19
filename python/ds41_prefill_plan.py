"""Dependency-based suffix plan after the final global KV source.

Earlier global KV sources require full prompt activations. Later layers depend
on that fixed global KV plus their own bounded raw window. Work backwards from
the last output window so every retained query has all prior-layer raw inputs.
Align starts backwards; independently rounding a closed-form cone can leave
holes when adjacent rounded starts differ by less than window_size-1.
"""

from dataclasses import dataclass
import operator


@dataclass(frozen=True)
class PrefillLayer:
    layer: int
    input_first: int
    query_first: int
    raw_kv_first: int
    end: int

    @property
    def queries(self):
        return self.end - self.query_first


def suffix_plan(tokens, layers, window, kv_sources, *, alignment=64):
    tokens, layers, window, alignment = map(
        operator.index, (tokens, layers, window, alignment)
    )
    sources = tuple(operator.index(x) for x in kv_sources)
    if (
        min(tokens, layers, window, alignment) < 1
        or not sources
        or any(x < 0 or x >= layers for x in sources)
    ):
        raise ValueError("invalid prefill dependency geometry")
    cut = max(sources)
    starts = [0] * layers
    # Preserve a final output window, including the final-logit position.
    required = max(0, tokens - window)
    for layer in range(layers - 1, cut, -1):
        starts[layer] = (required // alignment) * alignment
        required = max(0, starts[layer] - (window - 1))
    result = []
    previous = 0
    for layer, first in enumerate(starts):
        raw_first = max(0, first - (window - 1)) if layer > cut else 0
        if raw_first < previous:
            raise AssertionError("suffix plan dropped a live raw-window input")
        result.append(PrefillLayer(layer, previous, first, raw_first, tokens))
        previous = first
    return tuple(result)
