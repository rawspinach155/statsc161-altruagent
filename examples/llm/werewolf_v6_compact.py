"""Compact village-side analytical context for V6."""

from __future__ import annotations


def compact_v6_analysis(
    joint,
    robust=None,
    decision=None,
    communication=None,
):

    robust = robust or {}
    decision = decision or {}
    communication = communication or {}

    if not joint.get("available"):

        return {
            "available": False,
            "reason": joint.get("reason"),
        }

    private = joint["private_probabilities"]
    public = joint["public_probabilities"]

    role_rows = []

    for seat in sorted(private):

        role_rows.append([
            seat,
            round(private[seat]["wolf"], 3),
            round(private[seat]["seer"], 3),
            round(public[seat]["wolf"], 3),
            round(public[seat]["seer"], 3),
        ])

    claims = {}

    for seat, profile in joint.get(
        "claims", {}
    ).items():

        mechanical = profile.get(
            "mechanical_assessment", {}
        )

        claims[seat] = {
            "explicit_seer_claim": profile[
                "explicit_claim"
            ],

            "investigations": profile[
                "investigations"
            ],

            "report_strengths": profile.get(
                "report_strengths", {}
            ),

            "mechanically_consistent": mechanical.get(
                "mechanically_consistent", True
            ),

            "violations": mechanical.get(
                "violations", []
            ),
        }

    result = {
        "available": True,

        "role_probabilities": {
            "columns": [
                "seat",
                "private_wolf",
                "private_seer",
                "public_wolf",
                "public_seer",
            ],

            "rows": role_rows,
        },

        "public_claims": claims,

        "private_claim_assessments": joint.get(
            "private_claim_assessments", {}
        ),

        "private_world_count": joint[
            "private_world_count"
        ],

        "public_world_count": joint[
            "public_world_count"
        ],
    }

    if robust.get("available"):

        vote_rows = []

        for row in robust["rankings"]:

            utilities = row["scenario_utilities"]

            probabilities = row[
                "wolf_probabilities"
            ]

            outcomes = row[
                "primary_outcome_estimates"
            ]

            vote_rows.append([
                row["vote_target"],

                round(row["robust_utility"], 3),

                round(utilities["skeptical"], 3),

                round(utilities["primary"], 3),

                round(utilities["strong"], 3),

                round(
                    probabilities["primary"], 3
                ) if probabilities else None,

                round(
                    outcomes["wolf_eliminated"], 3
                ),

                round(
                    outcomes["nonwolf_eliminated"], 3
                ),

                round(
                    outcomes["no_elimination"], 3
                ),

                round(
                    outcomes[
                        "next_night_parity_risk"
                    ], 3
                ),
            ])

        result["robust_voting"] = {

            "columns": [
                "target",
                "robust_utility",
                "skeptical_utility",
                "primary_utility",
                "strong_utility",
                "primary_wolf_probability",
                "p_wolf_eliminated",
                "p_nonwolf_eliminated",
                "p_no_elimination",
                "p_next_night_parity",
            ],

            "rows": vote_rows,

            "near_optimal_targets": robust[
                "near_optimal_targets"
            ],

            "claim_scenarios": robust[
                "claim_scenarios"
            ],

            "risk_weight": robust[
                "risk_weight"
            ],
        }

    if decision.get("available"):

        suspect_rows = []

        for row in decision["suspect_rankings"]:

            suspect_rows.append([
                row["seat"],
                row["wolf_probability"],
                row["skeptical_wolf_probability"],
                row["strong_wolf_probability"],
                row["seer_probability"],
                row["evidence_quality"],
                row["modeled_vote_support"],
            ])

        result["village_decision"] = {

            "suspect_columns": [
                "seat",
                "primary_wolf",
                "skeptical_wolf",
                "strong_wolf",
                "seer_probability",
                "evidence_quality",
                "vote_support",
            ],

            "suspect_rows": suspect_rows,

            "meaningful_suspect": decision[
                "meaningful_suspect"
            ],

            "campaign_target": decision[
                "campaign_target"
            ],

            "campaign_alternatives": decision[
                "campaign_alternatives"
            ],

            "best_immediate_vote": decision[
                "best_immediate_vote"
            ],

            "confirmed_wolves": decision[
                "confirmed_wolves"
            ],

            "confirmed_nonwolves": decision[
                "confirmed_nonwolves"
            ],

            "credible_seer_claimants": decision[
                "credible_seer_claimants"
            ],

            "claimant_reviews": decision[
                "claimant_reviews"
            ],

            "role_evidence_weak": decision[
                "role_evidence_weak"
            ],

            "coalition_evidence_available": decision[
                "coalition_evidence_available"
            ],

            "urgent": decision["urgent"],

            "guidance": decision["guidance"],
        }

    if communication.get("available"):

        result["communication"] = communication

    result["interpretation"] = [

        "Verified game facts override heuristic estimates.",

        "Public investigation reports remain unverified.",

        "Voting support measures coordination, not guilt.",

        "Suspect rankings, campaign targets and final "
        "votes represent different strategic objectives.",

        "Do not treat small utility differences as "
        "decisive evidence.",

        "A plausible seer claimant is not immune "
        "from suspicion.",

        "Null voting target means abstention.",

        "All strategic recommendations are advisory.",
    ]

    return result
