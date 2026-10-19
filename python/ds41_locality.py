"""Static expert-set coverage on held-out logical routes, not cache hit rate."""

from collections import Counter


def validate_pilot(data):
    if data.get("status") != "COMPLETE":
        raise ValueError("completed route capture required")
    stats, routes, cases = data["journal"], data["routes"], data["cases"]
    if any(
        stats.get(k, 0)
        for k in ("pending", "transactions", "dropped", "staging_evicted", "evicted")
    ):
        raise ValueError("truncated/provisional routing history cannot be analyzed")
    identity = data["source_identity"]
    if stats.get("source_identity") != identity or len(identity) != 64:
        raise ValueError("checkpoint identity mismatch")
    if data.get("kernel_profile") != "reference; no MTP":
        raise ValueError("this pilot analysis assumes the fixed native expert profile")
    if len(cases) < 2 or len({c["request_hash"] for c in cases}) != len(cases):
        raise ValueError("independent requests required")
    layers = len(stats["retained_by_layer"])
    if layers < 1 or len({case["topic"] for case in cases}) != len(cases):
        raise ValueError("nonempty layer coverage and distinct topic labels required")
    expected = set()
    lengths = {}
    for case in cases:
        n, out = len(case["input_token_ids"]), len(case["output_token_ids"])
        if n < 1 or out < 1:
            raise ValueError("nonempty recorded input/output required")
        lengths[case["request_hash"]] = n
        expected.update(
            (case["request_hash"], layer, position)
            for layer in range(layers)
            for position in range(n + out - 1)
        )
    actual = set()
    for row in routes:
        key = (row["request_hash"], row["layer"], row["position"])
        if key in actual or key not in expected or row["epoch"] != 0:
            raise ValueError("duplicate/unknown route or non-native precision epoch")
        if row["phase"] != (
            "prefill" if row["position"] < lengths[row["request_hash"]] else "decode"
        ):
            raise ValueError("route phase inconsistent with recorded request")
        choices = row["experts"]
        if (
            len(choices) != 6
            or len(set(choices)) != 6
            or any(type(v) is not int or v < 0 for v in choices)
        ):
            raise ValueError("six distinct native main experts required")
        actual.add(key)
    if actual != expected or any(
        stats[k] != len(routes)
        for k in ("accepted_route_rows", "committed", "retained")
    ):
        raise ValueError("route capture is incomplete")
    return data


def resident_coverage(
    rows,
    training,
    evaluation,
    budgets,
    *,
    expert_bytes,
    phase=None,
    training_phase=None,
    evaluation_phase=None
):
    """Fit a static set only on training; held-out oracle is explicitly separate.

    Uniform canonical expert sizes. Unused capacity is left unassigned rather
    than filling it with knowledge of held-out routes. No dynamic demand loads,
    prefetch, evictions, latency, precision changes or hardware are simulated.
    """
    training, evaluation = set(training), set(evaluation)
    if phase is not None:
        if training_phase is not None or evaluation_phase is not None:
            raise ValueError("ambiguous phase configuration")
        training_phase = evaluation_phase = phase
    if (
        not training
        or not evaluation
        or (
            training & evaluation
            and (training_phase, evaluation_phase) != ("prefill", "decode")
        )
    ):
        raise ValueError("cohorts must be disjoint or chronological prefill-to-decode")
    if (
        type(expert_bytes) is not int
        or expert_bytes <= 0
        or any(
            p not in (None, "prefill", "decode")
            for p in (training_phase, evaluation_phase)
        )
    ):
        raise ValueError("invalid expert footprint/phase")
    counts = [Counter(), Counter()]
    for row in rows:
        for index, (requests, selected_phase) in enumerate(
            ((training, training_phase), (evaluation, evaluation_phase))
        ):
            if row["request_hash"] in requests and (
                selected_phase is None or row["phase"] == selected_phase
            ):
                counts[index].update(
                    (row["layer"], expert) for expert in row["experts"]
                )
    train, test = counts
    ranked = sorted(train, key=lambda key: (-train[key], key))
    oracle = sorted(test.values(), reverse=True)
    denominator = sum(test.values())
    result = []
    for budget in budgets:
        if type(budget) is not int or budget < 0:
            raise ValueError("nonnegative byte budget required")
        capacity = budget // expert_bytes
        selected = ranked[:capacity]
        result.append(
            dict(
                budget_bytes=budget,
                capacity_experts=capacity,
                selected_experts=len(selected),
                selected_bytes=len(selected) * expert_bytes,
                heldout_selections=denominator,
                heldout_selection_coverage=(
                    sum(test[k] for k in selected) / denominator
                    if denominator
                    else None
                ),
                heldout_oracle_coverage=(
                    sum(oracle[:capacity]) / denominator if denominator else None
                ),
            )
        )
    return result
