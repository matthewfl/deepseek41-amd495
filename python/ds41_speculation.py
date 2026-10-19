"""Greedy DSpark verification oracle, preceding batched target verification.

Every returned token comes from the target. Rejected proposals never enter KV.
This sequential path establishes semantics; it does not accelerate decoding.
"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class VerifiedBlock:
    """Committed outputs; target_steps includes discarded verification work."""

    tokens: tuple[int, ...]
    next_token: torch.Tensor
    last_hidden: torch.Tensor
    accepted_draft: int
    target_steps: int
    stopped: bool


@torch.inference_mode()
def verify_greedy(runtime, known_token, last_hidden, proposals, *, max_tokens, eos_id):
    """Consume the already-emitted known token; return up to five new tokens.

    A mismatch returns the target correction and ends the block. The final
    returned token remains unconsumed, ready for the next block. An open runtime
    transaction freezes expert precision, and errors restore target/draft state.
    """
    limit = _verification_limit(
        runtime, known_token, last_hidden, proposals, max_tokens, eos_id
    )
    transaction = runtime.begin_transaction()
    tokens, accepted = [], 0
    current, hidden = known_token, last_hidden
    stopped = False
    try:
        for index in range(limit):
            position = runtime.position
            current, _, hidden = runtime.forward(current.reshape(1, 1), position)
            runtime.seed_draft(hidden, position)
            token = int(current.item())
            tokens.append(token)
            match = token == int(proposals[0, index + 1])
            accepted += int(match)
            stopped = token == eos_id
            if stopped or not match:
                break
    except BaseException:
        runtime.rollback_transaction(transaction)
        runtime.commit_transaction(transaction)
        raise
    runtime.commit_transaction(transaction)
    return VerifiedBlock(
        tuple(tokens),
        current,
        hidden[:, -1:].contiguous(),
        accepted,
        len(tokens),
        stopped,
    )


def _verification_limit(
    runtime, known_token, last_hidden, proposals, max_tokens, eos_id
):
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("positive remaining output budget required")
    block = runtime.args.dspark_block_size
    if proposals.shape != (1, block + 1) or proposals.dtype != torch.int64:
        raise ValueError("native DSpark token block required")
    if known_token.numel() != 1 or int(proposals[0, 0]) != int(known_token.item()):
        raise ValueError("draft must start with the known target token")
    if (
        known_token.dtype != torch.int64
        or proposals.device != known_token.device
        or last_hidden.shape
        != (1, 1, runtime.args.dim * len(runtime.args.dspark_target_layer_ids))
        or last_hidden.dtype != torch.bfloat16
        or last_hidden.device != known_token.device
    ):
        raise ValueError("native known token and last target feature row required")
    if int(known_token.item()) == eos_id:
        raise ValueError("EOS must end generation before verification")
    limit = min(block, max_tokens)
    if runtime.position + limit > runtime.args.max_seq_len:
        raise ValueError("verification exceeds context limit")
    return limit


@torch.inference_mode()
def verify_batched_greedy(
    runtime, known_token, last_hidden, proposals, *, max_tokens, eos_id
):
    """Verify a native draft chunk; restore and replay only the valid prefix.

    The final emitted correction/EOS remains unconsumed. Both verification and
    any replay share one immutable expert-precision transaction.
    """
    limit = _verification_limit(
        runtime, known_token, last_hidden, proposals, max_tokens, eos_id
    )
    pool = getattr(runtime, "pool", None)
    if (
        getattr(pool, "routed_wmma", None) is not None
        and getattr(pool, "routed_gemv", None) is not None
        and not (getattr(pool, "routed_small_gemv", False) and limit <= 16)
    ):
        raise ValueError(
            "batched MTP requires a uniform expert path; select uniform WMMA or small GEMV with at most16positions"
        )
    transaction = runtime.begin_transaction()
    start = runtime.position
    try:
        predicted, _, hidden = runtime.forward(
            proposals[:, :limit].contiguous(), start, full_logits=True
        )
        target = predicted[0].tolist()
        draft = proposals[0, 1 : limit + 1].tolist()
        accepted, count, stopped = 0, 0, False
        for token, candidate in zip(target, draft):
            count += 1
            matched = token == candidate
            accepted += int(matched)
            stopped = token == eos_id
            if stopped or not matched:
                break
        steps = limit
        if count < limit:
            runtime.rollback_transaction(transaction)
            replay, _, hidden = runtime.forward(
                proposals[:, :count].contiguous(), start, full_logits=True
            )
            if not torch.equal(replay, predicted[:, :count]):
                raise RuntimeError("verification replay changed target decisions")
            steps += count
        runtime.seed_draft(hidden, start)
        current = predicted[:, count - 1].contiguous()
    except BaseException:
        runtime.rollback_transaction(transaction)
        runtime.commit_transaction(transaction)
        raise
    runtime.commit_transaction(transaction)
    return VerifiedBlock(
        tuple(target[:count]),
        current,
        hidden[:, -1:].contiguous(),
        accepted,
        steps,
        stopped,
    )
