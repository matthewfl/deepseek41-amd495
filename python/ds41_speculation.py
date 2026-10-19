"""Greedy DSpark verification oracle, preceding batched target verification.

Every returned token comes from the target. Rejected proposals never enter KV.
This sequential path establishes semantics; it does not accelerate decoding.
"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class VerifiedBlock:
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
