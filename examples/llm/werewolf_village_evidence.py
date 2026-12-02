"""Additional evidence assessment for village-aligned agents.

Uses existing V5.1 analysis without changing shared
inference, voting simulations, or wolf behavior.
"""

from __future__ import annotations


def seat_number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_mapping(mapping):
    return {
        seat_number(key): value
        for key, value in (mapping or {}).items()
        if seat_number(key) is not None
    }


def assess_village_evidence(parsed, analysis):

    living = set(parsed["alive"])
    own = parsed["own_seat"]
    candidates = sorted(living - {own})

    inference = analysis.get("inference", {})
    v5 = analysis.get("v5_analysis", {})

    joint = v5.get("joint_inference", {})
    voting = v5.get("voting_outcome_analysis", {})

    confirmed = normalize_mapping(
        inference.get("confirmed_roles", {})
    )

    investigations = normalize_mapping(
        inference.get("private_investigations", {})
    )

    claims = normalize_mapping(
        joint.get("public_claims", {})
    )

    assessments = normalize_mapping(
        joint.get("private_claim_assessments", {})
    )

    role_rows = {}

    for row in joint.get("role_probabilities", []):
        role_rows[row[0]] = {
            "wolf_probability": row[1],
            "seer_probability": row[2],
        }

    voting_rows = {}

    for row in voting.get("rankings", []):
        if isinstance(row, list) and len(row) >= 2:
            voting_rows[row[0]] = row[1]

    # Verified information.

    verified_wolves = [
        seat for seat in candidates
        if confirmed.get(seat) == "wolf"
    ]

    verified_nonwolves = [
        seat for seat in candidates
        if confirmed.get(seat) in {
            "villager", "seer", "nonwolf"
        }
    ]

    # Review potential seer claims.

    claimant_reviews = []

    for sender, profile in sorted(claims.items()):

        assessment = assessments.get(sender, {})
        contradictions = assessment.get("contradictions", [])
        matches = assessment.get("confirmed_matches", [])
        reports = profile.get("investigations", {})

        explicit = profile.get(
            "explicit_seer_claim", False
        )

        if not explicit and not reports:
            continue

        if sender == own:
            continue

        if (
            parsed["own_role"] == "seer"
            or confirmed.get(sender) in {"wolf", "villager"}
        ):
            status = "verified_not_seer"

        elif confirmed.get(sender) == "seer":
            status = "verified_seer"

        elif contradictions:
            status = "contradicted_claim"

        elif matches:
            status = "consistent_with_verified_facts"

        else:
            status = "unverified_claim"

        claimant_reviews.append({
            "seat": sender,
            "alive": sender in living,
            "status": status,
            "reported_results": reports,
            "confirmed_matches": matches,
            "contradictions": contradictions,
            "estimated_seer_probability":
                role_rows.get(sender, {}).get(
                    "seer_probability"
                ),
        })

    plausible_seer_claimants = [
        item["seat"]
        for item in claimant_reviews
        if item["alive"]
        and item["status"] in {
            "verified_seer",
            "consistent_with_verified_facts",
            "unverified_claim",
        }
    ]

    # Actual historical voting behavior.

    historical_votes = {
        seat: [] for seat in candidates
    }

    for round_record in parsed.get("vote_history", []):

        votes = normalize_mapping(
            round_record.get("votes", {})
        )

        for voter, target in votes.items():

            if voter not in historical_votes:
                continue

            target = seat_number(target)

            if target is None:
                continue

            role = confirmed.get(target)

            if role not in {
                "wolf", "seer", "villager", "nonwolf"
            }:
                continue

            historical_votes[voter].append({
                "day": round_record.get("day"),
                "target": target,
                "target_confirmed_role": role,
            })

    # Assess numerical uncertainty.

    unknown_candidates = [
        seat for seat in candidates
        if seat not in verified_nonwolves
        and seat not in verified_wolves
    ]

    probabilities = [
        role_rows[seat]["wolf_probability"]
        for seat in unknown_candidates
        if seat in role_rows
    ]

    probability_spread = (
        max(probabilities) - min(probabilities)
        if len(probabilities) >= 2
        else None
    )

    near_optimal = voting.get("near_optimal_targets", [])

    weak_vote_evidence = voting.get(
        "weak_evidence", True
    )

    near_uniform_suspicion = (
        probability_spread is not None
        and probability_spread <= 0.05
    )

    little_numerical_separation = (
        len(near_optimal) >= 3
        or near_uniform_suspicion
    )

    # Compare candidates.

    candidate_rows = []

    for seat in candidates:

        probabilities_for_seat = role_rows.get(seat, {})

        candidate_rows.append({
            "seat": seat,
            "verified_role": confirmed.get(seat),
            "wolf_probability":
                probabilities_for_seat.get("wolf_probability"),
            "seer_probability":
                probabilities_for_seat.get("seer_probability"),
            "voting_utility": voting_rows.get(seat),
            "plausible_seer_claimant":
                seat in plausible_seer_claimants,
            "votes_against_revealed_roles":
                historical_votes.get(seat, [])[-5:],
        })

    # Assess endgame urgency.

    endgame = inference.get("endgame", {})
    parity_gap = endgame.get("parity_gap")

    no_elimination_streak = endgame.get(
        "no_elimination_streak", 0
    )

    urgent = (
        parity_gap is not None
        and parity_gap <= 2
    ) or no_elimination_streak >= 2

    return {
        "available": True,

        "verified_living_wolves": verified_wolves,

        "verified_living_nonwolves": verified_nonwolves,

        "private_investigations": investigations,

        "seer_claim_reviews": claimant_reviews,

        "plausible_seer_claimants": plausible_seer_claimants,

        "weak_vote_evidence": weak_vote_evidence,

        "near_uniform_suspicion": near_uniform_suspicion,

        "little_numerical_separation":
            little_numerical_separation,

        "wolf_probability_spread":
            round(probability_spread, 3)
            if probability_spread is not None
            else None,

        "urgent_endgame": urgent,

        "candidate_comparison": candidate_rows,

        "interpretation": (
            "Voting utility estimates faction outcomes, "
            "not the probability a target is a wolf. "
            "A vote against a revealed wolf is useful "
            "context but does not establish innocence. "
            "An unverified seer claimant may be truthful "
            "or deceptive. Silence alone is weak evidence. "
            "Absence of extracted claims does not prove "
            "that no claims were made; inspect dialogue."
        ),
    }
