"""Advisory quality checks for village-side voting.

Uses only current-seat observations and analytical context.
Never reads historical game files or other seats' private data.
"""

from __future__ import annotations

import math

from examples.llm.werewolf_inference import (
    confirmed_roles,
)


VILLAGE_GUIDANCE = [
    (
        "Separate evidence of guilt from the popularity "
        "of a voting target. Consensus alone is not evidence."
    ),
    (
        "An investigation claim is unverified unless you "
        "personally performed the investigation or the "
        "result has been publicly confirmed."
    ),
    (
        "An explicit seer declaration is not independent "
        "corroboration of an investigation claim."
    ),
    (
        "Compare competing claims using specificity, "
        "consistency, revealed roles and voting history."
    ),
    (
        "Before voting against a seer claimant, evaluate "
        "the risk of eliminating the actual seer."
    ),
    (
        "When many voting alternatives have similar "
        "simulated utilities, prioritize substantive "
        "evidence rather than small numerical differences."
    ),
    (
        "Do not accuse someone solely for an incorrect "
        "vote if you made the same vote under similar "
        "information conditions."
    ),
    (
        "A previous voting proposal is not binding. "
        "Change it when meaningful evidence warrants "
        "a different decision."
    ),
]


def as_seat(value):

    if isinstance(value, bool):
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def probability_rows(analysis):

    rows = analysis.get(
        "joint_inference", {}
    ).get(
        "role_probabilities", []
    )

    result = {}

    for row in rows:

        if len(row) < 5:
            continue

        result[int(row[0])] = {
            "wolf": float(row[1]),
            "seer": float(row[2]),
            "public_wolf": float(row[3]),
            "public_seer": float(row[4]),
        }

    return result


def assess_vote(
    parsed,
    compact_joint,
    selected_target,
    legal_targets,
):

    if parsed.get("own_role") not in {
        "villager", "seer"
    }:

        return {
            "reconsider": False,
            "concerns": [],
        }

    if parsed.get("phase") != "day_vote":

        return {
            "reconsider": False,
            "concerns": [],
        }

    living = set(parsed["alive"])

    legal = set(legal_targets) & living

    legal.discard(parsed["own_seat"])

    selected = as_seat(selected_target)

    if selected not in legal:
        selected = None

    known = confirmed_roles(parsed)

    probabilities = probability_rows({
        "joint_inference": compact_joint,
    })

    claims = compact_joint.get(
        "public_claims", {}
    )

    confirmed_wolves = sorted(
        seat
        for seat in legal
        if known.get(seat) == "wolf"
    )

    concerns = []

    # Strongest case: ignoring verified private
    # information while a verified wolf is available.

    if (
        confirmed_wolves
        and selected not in confirmed_wolves
    ):

        concerns.append({
            "kind": "verified_wolf_available",

            "selected_target": selected,

            "verified_wolves": confirmed_wolves,

            "instruction": (
                "Reconsider whether the selected vote "
                "is preferable to a privately verified "
                "living wolf. Account for actual coalition "
                "viability and faction outcomes."
            ),
        })

    # Examine votes against investigation claimants.
    # Claimants remain unverified.

    profile = claims.get(
        selected,
        claims.get(str(selected), {}),
    )

    if profile and selected is not None:

        investigations = profile.get(
            "investigations", {}
        )

        reported_wolves = []

        for target, roles in investigations.items():

            seat = as_seat(target)

            if (
                seat in legal
                and seat != selected
                and list(roles) == ["wolf"]
            ):

                reported_wolves.append(seat)

        selected_probs = probabilities.get(
            selected, {}
        )

        if (
            reported_wolves
            and selected_probs.get("seer", 0) >= 0.10
            and known.get(selected) != "wolf"
        ):

            concerns.append({
                "kind": "investigation_claimant_targeted",

                "selected_target": selected,

                "reported_wolves": sorted(
                    set(reported_wolves)
                ),

                "estimated_seer_probability": (
                    selected_probs["seer"]
                ),

                "instruction": (
                    "Compare competing investigation "
                    "claims before eliminating this "
                    "possible seer. Claims may be false; "
                    "do not automatically trust them."
                ),
            })

    # Large differences in estimated suspicion may
    # justify reconsideration, but not automatic votes.

    candidates = [
        (seat, probabilities[seat]["wolf"])
        for seat in legal
        if seat in probabilities
        and math.isfinite(
            probabilities[seat]["wolf"]
        )
    ]

    if selected in probabilities and candidates:

        best_seat, best_probability = max(
            candidates,
            key=lambda item: item[1],
        )

        selected_probability = probabilities[
            selected
        ]["wolf"]

        if (
            best_seat != selected
            and best_probability >= 0.50
            and (
                best_probability
                - selected_probability
            ) >= 0.25
        ):

            concerns.append({
                "kind": "large_suspicion_difference",

                "selected_target": selected,

                "selected_wolf_probability": (
                    selected_probability
                ),

                "alternative_target": best_seat,

                "alternative_wolf_probability": (
                    best_probability
                ),

                "instruction": (
                    "Review the substantial difference "
                    "in estimated suspicion. Consider "
                    "evidence credibility and collective "
                    "voting consequences before deciding."
                ),
            })

    return {
        "reconsider": bool(concerns),
        "concerns": concerns,
    }


def vote_target_from_label(label):
    """Resolve a player position from a legal vote label."""
    import re

    label = str(label or "").strip()

    if label.casefold() == "abstain":
        return None

    match = re.fullmatch(
        r"Vote(?: to eliminate)? Player\s*(\d+)",
        label,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Unrecognized vote label: {label}"
        )

    return int(match.group(1))
