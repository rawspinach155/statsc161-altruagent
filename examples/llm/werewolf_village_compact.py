"""Compress village evidence for LLM consumption."""

from __future__ import annotations

from copy import deepcopy


def compact_village_evidence(evidence):

    result = deepcopy(evidence)

    # Already available in the original inference.
    result.pop("private_investigations", None)

    # Already available in the original endgame context.
    result.pop("urgent_endgame", None)

    # Remove repetitive candidate fields.
    # The original V5.1 role and voting tables remain
    # available to the LLM.

    rows = []

    for item in evidence.get(
        "candidate_comparison", []
    ):

        row = {
            "seat": item["seat"],
            "wolf_probability":
                item["wolf_probability"],
            "seer_probability":
                item["seer_probability"],
        }

        if item.get("verified_role") is not None:

            row["verified_role"] = (
                item["verified_role"]
            )

        if item.get(
            "plausible_seer_claimant"
        ):

            row["plausible_seer_claimant"] = True

        votes = item.get(
            "votes_against_revealed_roles", []
        )

        if votes:

            row["votes_against_revealed_roles"] = votes

        rows.append(row)

    result["candidate_comparison"] = rows

    # Original compact inference already includes
    # complete reported results and contradictions.
    # Retain the additional credibility assessment.

    reviews = []

    for item in evidence.get(
        "seer_claim_reviews", []
    ):

        if not item.get("alive"):
            continue

        reviews.append({
            "seat": item["seat"],
            "status": item["status"],
        })

    result["seer_claim_reviews"] = reviews

    result["interpretation"] = (
        "Heuristic probabilities are not certainty. "
        "Voting utility predicts faction outcomes, "
        "not individual guilt. "
        "Claims may be missed by the parser; "
        "inspect actual dialogue."
    )

    return result
