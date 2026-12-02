"""Evidence-aware village decision analysis.

Separate role suspicion, campaign recommendations,
and immediate voting utility.

All guidance remains advisory to the LLM.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.werewolf_v6_joint_inference import (
    analyze_joint_inference,
)

from examples.llm.werewolf_role_strategy import (
    get_endgame,
)

from examples.llm.werewolf_v6_evidence import (
    collect_vote_intentions,
)


STRONG_PROBABILITY = 0.55
STRONG_GAP = 0.15

MODERATE_GAP = 0.10
MODERATE_LIFT = 0.10

PROTECTED_SEER_PROBABILITY = 0.35
MIN_RELATIVE_SEER_PROBABILITY = 0.15
MIN_SEER_CREDIBILITY_LIFT = 2.0

EPSILON = 1e-8


def analyze_village_decision(
    parsed,
    memory,
    robust,
):

    if parsed["own_role"] not in {
        "villager", "seer"
    }:

        return {
            "available": False,
            "reason": "Village-side analysis only",
        }

    if not robust.get("available"):

        return {
            "available": False,
            "reason": "Robust voting unavailable",
        }

    own = parsed["own_seat"]
    living = set(parsed["alive"])

    joint = robust["primary_joint_inference"]

    private = joint["private_probabilities"]

    claim_free = analyze_joint_inference(
        parsed,
        memory,
        claim_strength=0.0,
    )

    if not claim_free.get("available"):
        return {
            "available": False,
            "reason": "Claim-free inference unavailable",
        }

    reference = claim_free["private_probabilities"]

    claims = joint.get("claims", {})

    assessments = joint.get(
        "private_claim_assessments", {}
    )

    candidates = sorted(living - {own})

    if not candidates:

        return {
            "available": False,
            "reason": "No living candidates",
        }

    intentions = collect_vote_intentions(
        parsed,
        memory,
    )["intentions"]

    support = defaultdict(float)

    for item in intentions.values():

        support[item["target"]] += (
            item["strength"]
        )

    # Average wolf probability among the other
    # living players. This adjusts as roles
    # become known and players are eliminated.

    reference_probability = (
        sum(
            private[seat]["wolf"]
            for seat in candidates
        )
        / len(candidates)
    )

    vote_rows = {
        row["vote_target"]: row
        for row in robust["rankings"]
    }

    confirmed_wolves = [
        seat
        for seat in candidates
        if reference[seat]["wolf"] >= 1 - EPSILON
    ]

    confirmed_nonwolves = [
        seat
        for seat in candidates
        if reference[seat]["wolf"] <= EPSILON
    ]

    credible_claimants = []
    claimant_reviews = []

    for seat, profile in claims.items():

        if seat not in living or seat == own:
            continue

        mechanical = profile.get(
            "mechanical_assessment", {}
        )

        consistent = mechanical.get(
            "mechanically_consistent", True
        )

        contradictions = assessments.get(
            seat, {}
        ).get("contradictions", [])

        seer_probability = private[seat]["seer"]

        prior_seer = reference[seat]["seer"]

        credibility_lift = (
            seer_probability / prior_seer
            if prior_seer > EPSILON
            else 0.0
        )

        plausible = (
            consistent
            and not contradictions
            and seat not in confirmed_wolves
            and prior_seer > EPSILON
            and (
                seer_probability
                >= PROTECTED_SEER_PROBABILITY
                or (
                    seer_probability
                    >= MIN_RELATIVE_SEER_PROBABILITY
                    and credibility_lift
                    >= MIN_SEER_CREDIBILITY_LIFT
                )
            )
        )

        if plausible:
            credible_claimants.append(seat)

        claimant_reviews.append({
            "seat": seat,
            "seer_probability": round(
                seer_probability, 4
            ),
            "claim_free_seer_probability": round(
                prior_seer, 4
            ),
            "seer_credibility_lift": round(
                credibility_lift, 4
            ),
            "mechanically_consistent": consistent,
            "contradictions": contradictions,
            "violations": mechanical.get(
                "violations", []
            ),
            "credible_claimant": plausible,
        })

    suspects = []

    for seat in candidates:

        row = vote_rows.get(seat, {})

        p = private[seat]["wolf"]

        others = [
            private[other]["wolf"]
            for other in candidates
            if other != seat
        ]

        gap = p - max(others, default=0)

        lift = p - reference_probability

        if seat in confirmed_wolves:

            quality = "confirmed"

        elif (
            p >= STRONG_PROBABILITY
            and (
                gap >= STRONG_GAP
                or lift >= STRONG_GAP
            )
        ):

            quality = "strong"

        elif (
            lift >= MODERATE_LIFT
            and (
                gap >= MODERATE_GAP
                or p - reference[seat]["wolf"]
                >= MODERATE_LIFT
            )
        ):

            quality = "moderate"

        else:

            quality = "weak"

        probabilities = row.get(
            "wolf_probabilities", {}
        )

        suspects.append({

            "seat": seat,

            "wolf_probability": round(p, 4),

            "seer_probability": round(
                private[seat]["seer"], 4
            ),

            "skeptical_wolf_probability": round(
                probabilities.get("skeptical", p),
                4,
            ),

            "strong_wolf_probability": round(
                probabilities.get("strong", p),
                4,
            ),

            "probability_lift": round(lift, 4),

            "gap_over_other_suspects": round(
                gap, 4
            ),

            "evidence_quality": quality,

            "modeled_vote_support": round(
                support.get(seat, 0.0), 3
            ),

            "robust_voting_utility": row.get(
                "robust_utility"
            ),

            "credible_seer_claimant": (
                seat in credible_claimants
            ),

            "confirmed_nonwolf": (
                seat in confirmed_nonwolves
            ),

        })

    suspects.sort(
        key=lambda row: (
            row["wolf_probability"],
            -row["seer_probability"],
        ),
        reverse=True,
    )

    campaign_candidates = [

        row for row in suspects

        if not row["confirmed_nonwolf"]

        and not row["credible_seer_claimant"]

        and row["evidence_quality"] in {
            "confirmed", "strong", "moderate"
        }
    ]

    campaign_target = (
        campaign_candidates[0]["seat"]
        if campaign_candidates
        else None
    )

    best_vote = robust["rankings"][0]

    best_suspect = suspects[0]

    # Avoid presenting an arbitrary top-ranked
    # player as a meaningful suspect when the
    # role distribution is nearly uniform.

    meaningful_suspect = (
        best_suspect["seat"]
        if best_suspect["evidence_quality"]
        != "weak"
        else None
    )

    endgame = get_endgame(parsed)

    urgent = (
        endgame.get("parity_gap", 999) <= 2
        or endgame.get(
            "no_elimination_streak", 0
        ) >= 2
    )

    # Use the primary simulator's actual
    # modeled endgame outcomes as a warning.

    for row in robust["rankings"]:

        outcomes = row[
            "primary_outcome_estimates"
        ]

        if (
            outcomes.get("wolf_win", 0) >= 0.20
            or outcomes.get(
                "next_night_parity_risk", 0
            ) >= 0.40
        ):

            urgent = True
            break

    if campaign_target is not None:

        guidance = (
            "Prioritize testing and organizing support "
            "around the evidence-supported campaign "
            "target. Public claims remain unverified "
            "unless confirmed by actual game facts. "
            "Do not replace this target solely because "
            "another player has more voting support."
        )

    elif urgent:

        guidance = (
            "Faction defeat may be imminent. Role "
            "evidence does not clearly distinguish a "
            "suspect. Compare concrete claims and "
            "voting outcomes, then consider a "
            "provisional vote. Do not invent evidence."
        )

    else:

        guidance = (
            "No sufficiently differentiated suspect "
            "has been identified. Ask targeted "
            "questions, clarify investigation reports, "
            "and evaluate contradictions. Do not "
            "campaign against a player merely because "
            "they rank first in Monte Carlo utility."
        )

    return {

        "available": True,

        "reference_wolf_probability": round(
            reference_probability, 4
        ),

        "suspect_rankings": suspects,

        "meaningful_suspect": meaningful_suspect,

        "campaign_target": campaign_target,

        "campaign_alternatives": [
            row["seat"]
            for row in campaign_candidates
        ],

        "best_immediate_vote": (
            best_vote["vote_target"]
        ),

        "best_immediate_vote_utility": (
            best_vote["robust_utility"]
        ),

        "near_optimal_votes": robust[
            "near_optimal_targets"
        ],

        "confirmed_wolves": confirmed_wolves,

        "confirmed_nonwolves": confirmed_nonwolves,

        "credible_seer_claimants": (
            credible_claimants
        ),

        "claimant_reviews": claimant_reviews,

        "role_evidence_weak": (
            meaningful_suspect is None
        ),

        "coalition_evidence_available": bool(
            intentions
        ),

        "urgent": urgent,

        "guidance": guidance,

        "note": (
            "Role probabilities are heuristic. "
            "Campaign recommendations and final "
            "voting recommendations answer different "
            "strategic questions. Credible claimants "
            "are not automatically confirmed seers."
        ),
    }
