"""Integrated Werewolf V5 voting analysis.

Combines:
- Joint wolf/seer inference
- Separate public and private knowledge
- Variable-strength voting intentions
- Conditional faction outcome simulation

All behavioral estimates remain heuristic.
"""

from __future__ import annotations

import random

from collections import Counter, defaultdict

from examples.llm.werewolf_inference import (
    resolve_wolf_count,
    analyze_endgame,
)

from examples.llm.werewolf_joint_inference import (
    enumerate_joint_worlds,
    calculate_world_weights,
    collect_role_claims,
    analyze_joint_inference,
)

from examples.llm.werewolf_evidence import (
    collect_vote_intentions,
)

from examples.llm.werewolf_voting import (
    resolve_plurality,
    evaluate_elimination,
)


# ============================================================
# PRIVATE CONFIGURATION DISTRIBUTION
# ============================================================

def build_private_configuration_distribution(
    parsed,
    memory,
    *,
    claim_strength=1.0,
    evidence_extractor=None,
):

    wolf_count = resolve_wolf_count(parsed)

    if wolf_count is None:
        return [], []

    worlds = enumerate_joint_worlds(
        parsed,
        wolf_count,
    )

    if not worlds:
        return [], []

    claims = collect_role_claims(
        parsed,
        memory,
        evidence_extractor=evidence_extractor,
    )

    weights = calculate_world_weights(
        worlds,
        parsed,
        claims,
        claim_strength=claim_strength,
    )

    # Marginalize over the seer identity.
    # Voting outcome transitions currently only
    # require the identities of the wolves.

    combined = defaultdict(float)

    for world, weight in zip(
        worlds,
        weights,
    ):

        combined[world["wolves"]] += weight

    return (
        list(combined),
        list(combined.values()),
    )


# ============================================================
# VOTER BEHAVIOR MODEL
# ============================================================

def build_integrated_vote_distribution(
    voter,
    parsed,
    configuration,
    public_probabilities,
    intentions,
    *,
    intention_scale=1.0,
):

    candidates = [
        seat
        for seat in parsed["alive"]
        if seat != voter
    ]

    if not candidates:
        return {None: 1.0}

    voter_is_wolf = (
        voter in configuration
    )

    weights = {}

    for target in candidates:

        public_suspicion = (
            public_probabilities.get(
                target, {}
            ).get("wolf", 0.5)
        )

        if voter_is_wolf:

            # Wolves know their own teammates.
            # They may still vote against a teammate
            # to establish credibility.

            weight = (
                0.20
                if target in configuration
                else 1.0
            )

        else:

            # Village-side voters do not inherit
            # our agent's private investigations.

            weight = (
                0.30 + public_suspicion
            )

        weights[target] = weight

    weights[None] = 0.15

    total = sum(weights.values())

    distribution = {
        target: weight / total

        for target, weight
        in weights.items()
    }

    intention = intentions.get(voter)

    if intention:

        target = intention.get("target")

        if target in candidates:

            strength = min(
                1.0,
                max(
                    0.0,
                    float(
                        intention.get("strength", 0.0)
                    ) * intention_scale,
                ),
            )

            distribution = {
                seat: probability * (1 - strength)

                for seat, probability
                in distribution.items()
            }

            distribution[target] += strength

    return distribution


# ============================================================
# FACTION UTILITY
# ============================================================

def faction_utility(rates, role):

    if role == "wolf":

        return (
            5.0 * rates["wolf_win"]
            - 5.0 * rates["village_win"]
            + rates["nonwolf_eliminated"]
            - rates["wolf_eliminated"]
            + 2.0 * rates["next_night_parity_risk"]
        )

    return (
        5.0 * rates["village_win"]
        - 5.0 * rates["wolf_win"]
        + rates["wolf_eliminated"]
        - rates["nonwolf_eliminated"]
        - 2.0 * rates["next_night_parity_risk"]
    )


# ============================================================
# INTEGRATED MONTE CARLO SIMULATION
# ============================================================

def simulate_integrated_voting(
    parsed,
    memory,
    *,
    joint_analysis=None,
    simulations=1000,
    seed=42,
    intention_scale=1.0,
    claim_strength=1.0,
    candidate_votes=None,
    near_optimal_margin=0.05,
    evidence_extractor=None,
):

    if simulations < 1:
        raise ValueError(
            "simulations must be positive"
        )

    living = sorted(set(parsed["alive"]))

    own_seat = parsed["own_seat"]

    if own_seat not in living:

        return {
            "available": False,
            "reason": "Own player is not alive",
        }

    if joint_analysis is None:

        joint_analysis = analyze_joint_inference(
            parsed,
            memory,
            claim_strength=claim_strength,
            evidence_extractor=evidence_extractor,
        )

    if not joint_analysis.get("available"):

        return {
            "available": False,
            "reason": "Joint inference unavailable",
        }

    configurations, weights = (
        build_private_configuration_distribution(
            parsed,
            memory,
            claim_strength=claim_strength,
            evidence_extractor=evidence_extractor,
        )
    )

    if not configurations:

        return {
            "available": False,
            "reason": "No feasible wolf configurations",
        }

    public_probs = joint_analysis[
        "public_probabilities"
    ]

    private_probs = joint_analysis[
        "private_probabilities"
    ]

    intention_analysis = collect_vote_intentions(
        parsed,
        memory,
    )

    intentions = intention_analysis[
        "intentions"
    ]

    initial_wolves = resolve_wolf_count(parsed)

    endgame = analyze_endgame(
        parsed,
        initial_wolves,
    )

    streak = endgame[
        "no_elimination_streak"
    ]

    if candidate_votes is None:

        candidate_votes = [
            seat
            for seat in living
            if seat != own_seat
        ] + [None]

    candidate_votes = list(
        dict.fromkeys(candidate_votes)
    )

    if not candidate_votes:

        return {
            "available": False,
            "reason": "No candidate votes",
        }

    if any(
        target is not None
        and (
            target not in living
            or target == own_seat
        )
        for target in candidate_votes
    ):

        raise ValueError(
            "Invalid candidate voting target"
        )

    rng = random.Random(seed)

    sampled_configs = rng.choices(
        configurations,
        weights=weights,
        k=simulations,
    )

    outcome_counts = {
        target: Counter()
        for target in candidate_votes
    }

    elimination_counts = {
        target: Counter()
        for target in candidate_votes
    }

    distribution_cache = {}

    for configuration in sampled_configs:

        other_votes = []

        for voter in living:

            if voter == own_seat:
                continue

            key = (configuration, voter)

            if key not in distribution_cache:

                distribution = (
                    build_integrated_vote_distribution(
                        voter,
                        parsed,
                        configuration,
                        public_probs,
                        intentions,
                        intention_scale=intention_scale,
                    )
                )

                distribution_cache[key] = (
                    list(distribution),
                    list(distribution.values()),
                )

            targets, probabilities = (
                distribution_cache[key]
            )

            vote = rng.choices(
                targets,
                weights=probabilities,
                k=1,
            )[0]

            other_votes.append(vote)

        # Compare all our possible actions against
        # identical samples of other players' votes.

        for target in candidate_votes:

            eliminated = resolve_plurality(
                other_votes + [target]
            )

            elimination_counts[target][
                eliminated
            ] += 1

            outcome = evaluate_elimination(
                parsed,
                configuration,
                eliminated,
                streak,
            )

            for field, value in outcome.items():

                outcome_counts[target][field] += int(
                    value
                )

    rankings = []

    for target in candidate_votes:

        rates = {
            field: count / simulations

            for field, count
            in outcome_counts[target].items()
        }

        utility = faction_utility(
            rates,
            parsed["own_role"],
        )

        outcomes = sorted(
            elimination_counts[target].items(),
            key=lambda item: item[1],
            reverse=True,
        )

        rankings.append({
            "vote_target": target,

            "target_private_wolf_probability": (
                round(
                    private_probs[target]["wolf"],
                    4,
                )
                if target is not None
                else None
            ),

            "target_public_wolf_probability": (
                round(
                    public_probs[target]["wolf"],
                    4,
                )
                if target is not None
                else None
            ),

            "faction_utility": round(utility, 4),

            "outcome_estimates": {
                field: round(rate, 4)

                for field, rate in rates.items()
            },

            "most_likely_eliminations": [
                {
                    "seat": seat,

                    "probability": round(
                        count / simulations,
                        4,
                    ),
                }

                for seat, count in outcomes[:5]
            ],
        })

    rankings.sort(
        key=lambda row: row["faction_utility"],
        reverse=True,
    )

    best_score = rankings[0][
        "faction_utility"
    ]

    near_optimal = [
        row["vote_target"]

        for row in rankings

        if best_score - row["faction_utility"]
        <= near_optimal_margin + 1e-9
    ]

    return {
        "available": True,

        "simulations": simulations,

        "possible_configurations": len(
            configurations
        ),

        "intentions": intentions,

        "intention_scale": intention_scale,

        "claim_strength": claim_strength,

        "rankings": rankings,

        "near_optimal_margin": near_optimal_margin,

        "near_optimal_targets": near_optimal,

        "weak_evidence_warning": (
            not intentions
            or all(
                item["kind"] == "suspicion"
                for item in intentions.values()
            )
        ),

        "assumptions": [
            "Private role assignments incorporate "
            "confirmed information and soft claims.",

            "Other village voters use an approximate "
            "public-information belief model.",

            "Wolf voters may know their teammates.",

            "Explicit intentions are uncertain; "
            "suspicions are much weaker signals.",

            "Voters are conditionally independent "
            "given sampled roles and intentions.",

            "Utilities are heuristic, not calibrated "
            "game-win probabilities.",

            "Near-optimal alternatives use a "
            "practical margin, not a statistical "
            "confidence interval.",
        ],
    }
