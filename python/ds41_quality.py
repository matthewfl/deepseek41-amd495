"""Numerical/distribution diagnostics; metrics alone do not certify quality."""

import torch


def tensor_metrics(reference, candidate):
    if reference.shape != candidate.shape or not reference.numel():
        raise ValueError("matching nonempty tensors required")
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    got = candidate.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(ref).all() or not torch.isfinite(got).all():
        raise ValueError("finite tensors required")
    error = got - ref
    return dict(
        nmse=float(error.square().sum() / ref.square().sum().clamp_min(1e-30)),
        max_abs_error=float(error.abs().max()),
        cosine=float(
            torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0)
        ),
        exact_values=int((reference.cpu() == candidate.cpu()).sum()),
        values=ref.numel(),
    )


def distribution_metrics(reference, candidate, *, top_k=20):
    if (
        reference.shape != candidate.shape
        or reference.ndim < 1
        or not reference.numel()
    ):
        raise ValueError("matching nonempty logit tensors required")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("positive top-k required")
    ref = (
        reference.detach()
        .to(device="cpu", dtype=torch.float64)
        .reshape(-1, reference.shape[-1])
    )
    got = candidate.detach().to(device="cpu", dtype=torch.float64).reshape_as(ref)
    result = tensor_metrics(ref, got)
    ref_centered = ref - ref.mean(-1, keepdim=True)
    got_centered = got - got.mean(-1, keepdim=True)
    logp, logq = ref.log_softmax(-1), got.log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    winner = ref.argmax(-1)
    gold_logits = got.gather(-1, winner[:, None])
    gold_ranks = (got > gold_logits).sum(-1) + 1
    gold_ties = (got == gold_logits).sum(-1)
    k = min(top_k, ref.shape[-1])
    top_ref, top_got = ref.topk(k, -1).indices, got.topk(k, -1).indices
    overlap = (top_ref[:, :, None] == top_got[:, None, :]).any(-1).float().mean(-1)
    result.update(
        centered_logit_nmse=tensor_metrics(ref_centered, got_centered)["nmse"],
        rows=ref.shape[0],
        top1_agreement=float((winner == got.argmax(-1)).double().mean()),
        top_k=k,
        top_k_overlap=float(overlap.double().mean()),
        mean_kl_reference_to_candidate=float(
            (p * (logp - logq)).sum(-1).clamp_min(0).mean()
        ),
        mean_total_variation=float((p - q).abs().sum(-1).mean() / 2),
        reference_winner_probabilities=p.gather(-1, winner[:, None]).flatten().tolist(),
        candidate_reference_winner_probabilities=q.gather(-1, winner[:, None])
        .flatten()
        .tolist(),
        reference_top1=winner.tolist(),
        candidate_top1=got.argmax(-1).tolist(),
        reference_winner_candidate_ranks=gold_ranks.tolist(),
        reference_winner_candidate_ties=gold_ties.tolist(),
        reference_winner_candidate_logit_gaps=(got.max(-1).values - gold_logits.flatten()).tolist(),
        mean_reference_winner_reciprocal_rank=float((1.0 / gold_ranks.double()).mean()),
        rank_definition='1 + number of candidate logits strictly greater than the reference winner; ties reported separately',
    )
    return result
