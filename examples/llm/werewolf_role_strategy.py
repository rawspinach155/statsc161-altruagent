"""Role-specific strategic analysis for Werewolf V5.

Recommendations use only current-match information
available to the assigned player.

All strategic scores are heuristic, not calibrated
probabilities of winning the game.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.werewolf_inference import (
    binary_entropy,
    confirmed_roles,
    analyze_endgame,
    resolve_wolf_count,
)

from examples.llm.werewolf_evidence import (
    collect_vote_intentions,
)


# ============================================================
# SHARED STRATEGIC INFORMATION
# ============================================================

def get_endgame(parsed):

    wolf_count = resolve_wolf_count(parsed)

    if wolf_count is None:
        return {}

    return analyze_endgame(
        parsed,
        wolf_count,
    )


def get_public_support(parsed, memory):

    intentions = collect_vote_intentions(
        parsed,
        memory,
    )["intentions"]

    support = defaultdict(float)

    for intention in intentions.values():

        support[intention["target"]] += (
            intention["strength"]
        )

    return dict(support)


def get_claim_disputes(joint_analysis):

    reports = defaultdict(set)

    for profile in joint_analysis.get(
        "claims", {}
    ).values():

        for target, roles in (
            profile["investigations"].items()
        ):

            reports[target].update(roles)

    return {
        seat
        for seat, roles in reports.items()
        if len(roles) > 1
    }


# ============================================================
# SEER INVESTIGATION RANKINGS
# ============================================================

def rank_seer_investigations(
    parsed,
    memory,
    joint_analysis,
):

    if parsed["own_role"] != "seer":
        return []

    if not joint_analysis.get("available"):
        return []

    known = confirmed_roles(parsed)

    private = joint_analysis[
        "private_probabilities"
    ]

    public = joint_analysis[
        "public_probabilities"
    ]

    disputes = get_claim_disputes(
        joint_analysis
    )

    support = get_public_support(
        parsed,
        memory,
    )

    endgame = get_endgame(parsed)

    parity_gap = endgame.get(
        "parity_gap", 999
    )

    urgent = parity_gap <= 2

    maximum_support = max(
        [1.0, *support.values()]
    )

    rankings = []

    for seat in parsed["alive"]:

        if seat == parsed["own_seat"]:
            continue

        if seat in known:
            continue

        probability = private[seat]["wolf"]

        if (
            probability <= 1e-9
            or probability >= 1 - 1e-9
        ):
            continue

        information = binary_entropy(
            probability
        )

        public_uncertainty = binary_entropy(
            public[seat]["wolf"]
        )

        voting_relevance = (
            support.get(seat, 0.0)
            / maximum_support
        )

        disputed = seat in disputes

        # Near parity, finding an actionable wolf
        # becomes more important than maximizing
        # uncertainty reduction alone.

        discovery_weight = (
            1.5 if urgent else 0.8
        )

        score = (
            information
            + discovery_weight * probability
            + 0.35 * public_uncertainty
            + 0.45 * voting_relevance
            + 0.50 * int(disputed)
        )

        rankings.append({
            "seat": seat,

            "investigation_score": round(
                score, 4
            ),

            "wolf_probability": round(
                probability, 4
            ),

            "information_gain_bits": round(
                information, 4
            ),

            "public_uncertainty_bits": round(
                public_uncertainty, 4
            ),

            "voting_relevance": round(
                voting_relevance, 4
            ),

            "conflicting_public_claims": disputed,

            "urgent_endgame": urgent,
        })

    rankings.sort(
        key=lambda row: (
            row["investigation_score"],
            row["wolf_probability"],
        ),
        reverse=True,
    )

    return rankings


# ============================================================
# SEER DISCLOSURE ANALYSIS
# ============================================================

def analyze_seer_disclosure(
    parsed,
    joint_analysis,
):

    if parsed["own_role"] != "seer":
        return {}

    own = parsed["own_seat"]

    living = set(parsed["alive"])

    investigations = parsed[
        "investigations"
    ]

    known_living_wolves = sorted(
        seat

        for seat, role
        in investigations.items()

        if seat in living
        and role == "wolf"
    )

    known_living_nonwolves = sorted(
        seat

        for seat, role
        in investigations.items()

        if seat in living
        and role in {"villager", "seer"}
    )

    own_claim = joint_analysis.get(
        "claims", {}
    ).get(own, {})

    already_claimed = bool(
        own_claim.get("explicit_claim")
    )

    public_reports = own_claim.get(
        "investigations", {}
    )

    unrevealed_wolves = [
        seat

        for seat in known_living_wolves

        if "wolf" not in public_reports.get(
            seat, []
        )
    ]

    unrevealed_nonwolves = [
        seat

        for seat in known_living_nonwolves

        if "nonwolf" not in public_reports.get(
            seat, []
        )
    ]

    endgame = get_endgame(parsed)

    urgent = (
        endgame.get("parity_gap", 999) <= 2
        or endgame.get(
            "no_elimination_streak", 0
        ) >= 2
    )

    competing_claimants = [
        seat

        for seat, profile
        in joint_analysis.get(
            "claims", {}
        ).items()

        if seat != own
        and seat in living
        and (
            profile["explicit_claim"]
            or profile["investigations"]
        )
    ]

    if urgent and (
        unrevealed_wolves
        or unrevealed_nonwolves
    ):

        guidance = (
            "Consider revealing actionable private "
            "results promptly. Faction survival may "
            "outweigh keeping the seer identity hidden."
        )

    elif unrevealed_wolves:

        guidance = (
            "A living confirmed wolf is valuable "
            "actionable information. Evaluate whether "
            "revealing the result can organize a vote, "
            "balanced against exposure to night attacks."
        )

    elif already_claimed:

        guidance = (
            "Your seer role has already been publicly "
            "claimed. Maintain a consistent factual "
            "record of investigations."
        )

    else:

        guidance = (
            "Avoid revealing the seer identity solely "
            "to share low-value information. Reassess "
            "if elimination danger or voting urgency "
            "increases."
        )

    return {
        "known_living_wolves": known_living_wolves,

        "known_living_nonwolves": (
            known_living_nonwolves
        ),

        "unrevealed_wolf_results": (
            unrevealed_wolves
        ),

        "unrevealed_nonwolf_results": (
            unrevealed_nonwolves
        ),

        "already_claimed_seer": already_claimed,

        "competing_claimants": competing_claimants,

        "urgent_endgame": urgent,

        "guidance": guidance,
    }


# ============================================================
# WOLF NIGHT TARGET ANALYSIS
# ============================================================

def rank_wolf_night_targets(
    parsed,
    memory,
    joint_analysis,
):

    if parsed["own_role"] != "wolf":
        return []

    if not joint_analysis.get("available"):
        return []

    private = joint_analysis[
        "private_probabilities"
    ]

    public = joint_analysis[
        "public_probabilities"
    ]

    teammates = {
        parsed["own_seat"],
        *parsed["fellow_wolves"],
    }

    living = set(parsed["alive"])

    living_wolves = teammates & living

    living_nonwolves = living - teammates

    claims = joint_analysis.get(
        "claims", {}
    )

    support = get_public_support(
        parsed,
        memory,
    )

    immediate_parity = (
        len(living_wolves)
        >= len(living_nonwolves) - 1
    )

    rankings = []

    for seat in sorted(living_nonwolves):

        seer_probability = private[
            seat
        ]["seer"]

        public_suspicion = public[
            seat
        ]["wolf"]

        antiwolf_votes = sum(
            record["votes"].get(seat)
            in teammates

            for record
            in parsed["vote_history"]
        )

        profile = claims.get(
            seat, {}
        )

        exposed_wolves = sum(
            target in living_wolves
            and "wolf" in roles

            for target, roles
            in profile.get(
                "investigations", {}
            ).items()
        )

        antiwolf_intentions = 0

        for message in memory.get_public_messages():

            if message["sender"] != seat:
                continue

            if message.get(
                "day_first_observed"
            ) != parsed["day"]:
                continue

            # Reuse the structured extraction module
            # rather than searching raw text.

            from examples.llm.werewolf_evidence import (
                extract_evidence,
            )

            signals = extract_evidence(
                message["content"],
                parsed["all_seats"],
            )

            antiwolf_intentions += int(
                any(
                    item["kind"] in {
                        "commitment",
                        "proposal",
                        "tentative",
                    }
                    and item["target"]
                    in living_wolves

                    for item in signals
                )
            )

        # Repeated statements receive capped value.
        antiwolf_pressure = (
            min(3, antiwolf_votes) * 0.6
            + min(2, antiwolf_intentions) * 0.4
        )

        score = (
            5.0 * seer_probability
            + antiwolf_pressure
            + 1.2 * min(3, exposed_wolves)
            + 0.6 * (1 - public_suspicion)
            - 0.3 * min(
                3.0,
                support.get(seat, 0.0),
            )
        )

        rankings.append({
            "seat": seat,

            "night_target_score": round(
                score, 4
            ),

            "estimated_seer_probability": round(
                seer_probability, 4
            ),

            "public_wolf_probability": round(
                public_suspicion, 4
            ),

            "historical_antiwolf_votes": (
                antiwolf_votes
            ),

            "reported_living_wolves": (
                exposed_wolves
            ),

            "antiwolf_pressure": round(
                antiwolf_pressure, 4
            ),

            "successful_kill_reaches_parity": (
                immediate_parity
            ),
        })

    rankings.sort(
        key=lambda row: (
            row["night_target_score"],
            row["estimated_seer_probability"],
        ),
        reverse=True,
    )

    return rankings


# ============================================================
# COMPLETE ROLE STRATEGY
# ============================================================

def analyze_role_strategy(
    parsed,
    memory,
    joint_analysis,
):

    if not joint_analysis.get("available"):

        return {
            "available": False,
            "reason": "Joint inference unavailable",
        }

    return {
        "available": True,

        "role": parsed["own_role"],

        "seer_investigation_rankings": (
            rank_seer_investigations(
                parsed,
                memory,
                joint_analysis,
            )
        ),

        "seer_disclosure_analysis": (
            analyze_seer_disclosure(
                parsed,
                joint_analysis,
            )
        ),

        "wolf_night_target_rankings": (
            rank_wolf_night_targets(
                parsed,
                memory,
                joint_analysis,
            )
        ),

        "endgame": get_endgame(parsed),

        "note": (
            "These are heuristic strategic rankings. "
            "Use actual legal actions, current dialogue, "
            "confirmed facts, and faction objectives "
            "when choosing an action."
        ),
    }
