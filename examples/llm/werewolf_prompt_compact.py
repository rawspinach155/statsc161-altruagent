"""Compact analytical context for Werewolf V5.1.

Compression affects only the information sent to
the LLM, not the underlying analytical calculations.
"""

from __future__ import annotations

from copy import deepcopy


def rounded(value, digits=3):

    if isinstance(value, float):
        return round(value, digits)

    return value


# ============================================================
# ROLE PROBABILITIES
# ============================================================

def compact_joint_inference(joint):

    private = joint["private_probabilities"]
    public = joint["public_probabilities"]

    rows = []

    for seat in sorted(private):

        rows.append([
            seat,
            round(private[seat]["wolf"], 3),
            round(private[seat]["seer"], 3),
            round(public[seat]["wolf"], 3),
            round(public[seat]["seer"], 3),
        ])

    assessments = {}

    for seat, profile in joint.get(
        "private_claim_assessments", {}
    ).items():

        assessments[seat] = {
            "confirmed_matches": profile.get(
                "confirmed_matches", []
            ),
            "contradictions": profile.get(
                "contradictions", []
            ),
        }

    claims = {}

    for seat, profile in joint.get(
        "claims", {}
    ).items():

        claims[seat] = {
            "explicit_seer_claim": profile[
                "explicit_claim"
            ],
            "investigations": profile[
                "investigations"
            ],
        }

    return {
        "columns": [
            "seat",
            "private_wolf",
            "private_seer",
            "public_wolf",
            "public_seer",
        ],

        "role_probabilities": rows,

        "private_world_count": joint[
            "private_world_count"
        ],

        "public_world_count": joint[
            "public_world_count"
        ],

        "public_claims": claims,

        "private_claim_assessments": assessments,
    }


# ============================================================
# VOTING OUTCOMES
# ============================================================

def compact_voting(voting):

    if not voting.get("available"):
        return voting

    rows = []

    for item in voting["rankings"]:

        rates = item["outcome_estimates"]

        rows.append([
            item["vote_target"],
            round(item["faction_utility"], 3),
            round(rates["wolf_eliminated"], 3),
            round(rates["nonwolf_eliminated"], 3),
            round(rates["no_elimination"], 3),
            round(rates["village_win"], 3),
            round(rates["wolf_win"], 3),
            round(rates["next_night_parity_risk"], 3),
            round(rates["self_eliminated"], 3),
        ])

    likely_eliminations = {}

    # Preserve detailed elimination forecasts
    # for the three highest-ranked alternatives.
    for item in voting["rankings"][:3]:

        target = item["vote_target"]

        key = (
            "abstain"
            if target is None
            else str(target)
        )

        likely_eliminations[key] = [
            [
                outcome["seat"],
                round(outcome["probability"], 3),
            ]

            for outcome in item[
                "most_likely_eliminations"
            ][:3]
        ]

    return {
        "available": True,

        "columns": [
            "vote_target",
            "utility",
            "p_wolf_eliminated",
            "p_nonwolf_eliminated",
            "p_no_elimination",
            "p_village_win_now",
            "p_wolf_win_now",
            "p_next_night_parity",
            "p_self_eliminated",
        ],

        "rankings": rows,

        "near_optimal_targets": voting[
            "near_optimal_targets"
        ],

        "weak_evidence": voting[
            "weak_evidence_warning"
        ],

        "simulations": voting["simulations"],

        "likely_eliminations_top3": (
            likely_eliminations
        ),
    }


# ============================================================
# ROLE-SPECIFIC STRATEGY
# ============================================================

def compact_role_strategy(strategy):

    result = {
        "role": strategy["role"],
    }

    investigation_rows = []

    for item in strategy.get(
        "seer_investigation_rankings", []
    ):

        investigation_rows.append([
            item["seat"],
            item["investigation_score"],
            item["wolf_probability"],
            item["information_gain_bits"],
            item["voting_relevance"],
            item["conflicting_public_claims"],
        ])

    if investigation_rows:

        result["seer_investigations"] = {
            "columns": [
                "seat",
                "score",
                "wolf_probability",
                "information_gain",
                "vote_relevance",
                "disputed_claim",
            ],
            "rankings": investigation_rows,
        }

    disclosure = strategy.get(
        "seer_disclosure_analysis", {}
    )

    if disclosure:

        result["seer_disclosure"] = disclosure

    night_rows = []

    for item in strategy.get(
        "wolf_night_target_rankings", []
    ):

        night_rows.append([
            item["seat"],
            item["night_target_score"],
            item["estimated_seer_probability"],
            item["historical_antiwolf_votes"],
            item["reported_living_wolves"],
            item["successful_kill_reaches_parity"],
        ])

    if night_rows:

        result["wolf_night_targets"] = {
            "columns": [
                "seat",
                "score",
                "seer_probability",
                "antiwolf_votes",
                "reported_wolves",
                "kill_reaches_parity",
            ],
            "rankings": night_rows,
        }

    return result


# ============================================================
# DISCUSSION CONTEXT
# ============================================================

def compact_discussion(discussion):

    result = {
        "recent_public_messages": discussion.get(
            "recent_public_messages", []
        ),

        "recent_private_messages": discussion.get(
            "recent_private_messages", []
        ),

        "vote_consistency": discussion.get(
            "vote_consistency", {}
        ),

        "unique_chat_messages": discussion.get(
            "unique_chat_messages", 0
        ),
    }

    # Preserve notable older information
    # without duplicating generic player profiles.

    profiles = {}

    for seat, profile in discussion.get(
        "player_profiles", {}
    ).items():

        useful = {}

        for key in [
            "possible_seer_claims",
            "reported_role_claims",
            "possible_vote_commitments",
            "possible_suspicion_counts",
        ]:

            value = profile.get(key)

            if value:

                useful[key] = (
                    value[-5:]
                    if isinstance(value, list)
                    else value
                )

        if useful:
            profiles[seat] = useful

    if profiles:

        result["historical_player_signals"] = (
            profiles
        )

    return result


# ============================================================
# COMPLETE PROMPT COMPRESSION
# ============================================================

def compact_analysis(analysis):

    original = deepcopy(analysis)

    v5 = original.get("v5_analysis", {})

    # Keep original V3 context whenever
    # the V5 analytical engine is unavailable.
    if not v5.get("available"):
        return original

    inference = original["inference"]

    joint = v5["joint_inference"]

    intentions = v5[
        "structured_vote_intentions"
    ].get("intentions", {})

    compact_intentions = {
        seat: {
            "target": item["target"],
            "kind": item["kind"],
            "strength": item["strength"],
        }

        for seat, item in intentions.items()
    }

    communication = deepcopy(
        v5.get("communication_strategy", {})
    )

    communication.pop("note", None)

    result = {
        "inference": {
            "confirmed_roles": inference.get(
                "confirmed_roles", {}
            ),

            "private_investigations": inference.get(
                "private_investigations", {}
            ),

            "fellow_wolves": inference.get(
                "fellow_wolves", []
            ),

            "initial_wolf_count": inference.get(
                "initial_wolf_count"
            ),

            "endgame": inference.get(
                "endgame", {}
            ),
        },

        "discussion_memory": compact_discussion(
            original.get(
                "discussion_memory", {}
            )
        ),

        "own_recent_messages": [
            {
                "day": item.get("day"),
                "recipients": item.get("recipients"),
                "content": item.get("content"),
            }

            for item in original.get(
                "own_recent_messages", []
            )
        ],

        "v5_analysis": {
            "available": True,

            "joint_inference": (
                compact_joint_inference(joint)
            ),

            "structured_vote_intentions": (
                compact_intentions
            ),

            "voting_outcome_analysis": (
                compact_voting(
                    v5["voting_outcome_analysis"]
                )
            ),

            "role_strategy": (
                compact_role_strategy(
                    v5["role_strategy"]
                )
            ),

            "communication_strategy": (
                communication
            ),
        },
    }

    return result
