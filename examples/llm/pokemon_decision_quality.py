"""Advisory tactical reconsideration for Pokemon V9."""

from math import isfinite


MIN_SCORE_GAP = 25.0
MIN_KNOCKOUT_DIFFERENCE = 0.5
MIN_RECONSIDERATION_SECONDS = 8.0


def valid_number(value):

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def assess_candidate_decision(choice, answer):

    candidates = choice.prompt.get(
        "tactical_candidates"
    ) or []

    if len(candidates) < 2:
        return None

    selected_id = answer.get("candidate_id")

    if selected_id == "alternative":
        return None

    evaluated = [
        candidate
        for candidate in candidates
        if valid_number(candidate.get("score"))
    ]

    if len(evaluated) < 2:
        return None

    selected = next(
        (
            candidate
            for candidate in evaluated
            if candidate["candidate_id"] == selected_id
        ),
        None,
    )

    if selected is None:
        return None

    best = max(
        evaluated,
        key=lambda candidate: candidate["score"],
    )

    if selected_id == best["candidate_id"]:
        return None

    gap = best["score"] - selected["score"]

    selected_losses = selected.get(
        "expected_ally_knockouts"
    )

    best_losses = best.get(
        "expected_ally_knockouts"
    )

    selected_kos = selected.get(
        "expected_opponent_knockouts"
    )

    best_kos = best.get(
        "expected_opponent_knockouts"
    )

    ally_difference = None
    opponent_difference = None

    if (
        valid_number(selected_losses)
        and valid_number(best_losses)
    ):
        ally_difference = selected_losses - best_losses

    if (
        valid_number(selected_kos)
        and valid_number(best_kos)
    ):
        opponent_difference = best_kos - selected_kos

    reasons = []

    if gap >= MIN_SCORE_GAP:

        reasons.append(
            f"Selected candidate scores {gap:.2f} "
            "points below the strongest evaluated candidate."
        )

    if (
        gap > 0
        and ally_difference is not None
        and ally_difference >= MIN_KNOCKOUT_DIFFERENCE
        and opponent_difference is not None
        and opponent_difference >= 0
    ):

        reasons.append(
            "Selected candidate has substantially "
            "higher expected allied knockout risk "
            "without higher expected opponent knockouts."
        )

    if not reasons:
        return None

    return {

        "selected_candidate": selected_id,

        "recommended_candidate": best["candidate_id"],

        "selected_score": selected["score"],

        "recommended_score": best["score"],

        "score_gap": round(gap, 3),

        "reasons": reasons,

        "instruction": (
            "Reconsider your decision using the "
            "candidate scores, protection risks, "
            "and expected knockouts. "
            "You may retain your original decision "
            "if a concrete longer-term strategic "
            "consideration justifies it. "
            "Return a complete answer using the "
            "same required JSON schema."
        ),
    }
