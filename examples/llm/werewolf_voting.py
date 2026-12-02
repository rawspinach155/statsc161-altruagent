"""Uncertainty-aware Werewolf voting analysis.

Uses only information visible to the current player.

Voting predictions are heuristic simulations,
not calibrated probabilities or observed votes.
"""

from __future__ import annotations

import math
import random

from collections import Counter

from examples.llm.werewolf_inference import (
    enumerate_configurations,
    configuration_log_weight,
    resolve_wolf_count,
    analyze_endgame,
)


# ============================================================
# CONFIGURATION DISTRIBUTION
# ============================================================

def configuration_distribution(parsed):

    wolf_count = resolve_wolf_count(parsed)

    if wolf_count is None:
        return [], []

    configurations = enumerate_configurations(
        parsed,
        wolf_count,
    )

    if not configurations:
        return [], []

    log_weights = [
        configuration_log_weight(config, parsed)
        for config in configurations
    ]

    maximum = max(log_weights)

    weights = [
        math.exp(value - maximum)
        for value in log_weights
    ]

    total = sum(weights)

    return configurations, [
        value / total
        for value in weights
    ]


# ============================================================
# VOTING INTENTION MODEL
# ============================================================

def build_vote_distribution(
    voter,
    parsed,
    probabilities,
    commitments,
    configuration,
    *,
    commitment_strength=0.70,
):

    candidates = [
        seat
        for seat in parsed["alive"]
        if seat != voter
    ]

    if not candidates:
        return {None: 1.0}

    weights = {}

    voter_is_wolf = (
        voter in configuration
    )

    for target in candidates:

        suspicion = float(
            probabilities.get(target, 0.5)
        )

        # Keep nonzero uncertainty even when the
        # current agent has strong private evidence.
        #
        # Other players do not necessarily know
        # what our agent knows.

        public_proxy = (
            0.5 + 0.4 * (suspicion - 0.5)
        )

        if voter_is_wolf:

            weight = (
                0.15
                if target in configuration
                else 1.0
            )

        else:

            weight = (
                0.35 + public_proxy
            )

        weights[target] = weight

    # Small baseline probability of abstaining.
    weights[None] = 0.15

    total = sum(weights.values())

    distribution = {
        target: weight / total
        for target, weight in weights.items()
    }

    stated_target = commitments.get(voter)

    if stated_target in candidates:

        strength = min(
            1.0,
            max(0.0, commitment_strength),
        )

        distribution = {
            target: probability * (1 - strength)
            for target, probability
            in distribution.items()
        }

        distribution[stated_target] += strength

    return distribution


# ============================================================
# PLURALITY VOTING
# ============================================================

def resolve_plurality(votes):

    counts = Counter(
        target
        for target in votes
        if target is not None
    )

    if not counts:
        return None

    maximum = max(counts.values())

    leaders = [
        seat
        for seat, count in counts.items()
        if count == maximum
    ]

    if len(leaders) != 1:
        return None

    return leaders[0]


# ============================================================
# FACTION OUTCOME ANALYSIS
# ============================================================

def evaluate_elimination(
    parsed,
    configuration,
    eliminated,
    no_elimination_streak,
):

    living = set(parsed["alive"])

    wolves = living & configuration

    nonwolves = living - wolves

    eliminated_wolf = (
        eliminated is not None
        and eliminated in wolves
    )

    eliminated_nonwolf = (
        eliminated is not None
        and eliminated in nonwolves
    )

    remaining_wolves = (
        len(wolves) - int(eliminated_wolf)
    )

    remaining_nonwolves = (
        len(nonwolves) - int(eliminated_nonwolf)
    )

    new_streak = (
        no_elimination_streak + 1
        if eliminated is None
        else 0
    )

    village_win = remaining_wolves == 0

    wolf_win = (
        not village_win
        and (
            remaining_wolves >= remaining_nonwolves
            or new_streak >= 3
        )
    )

    # Conditional danger if wolves successfully
    # eliminate one nonwolf during the next night.

    next_night_parity = (
        not village_win
        and not wolf_win
        and remaining_nonwolves > 0
        and remaining_wolves
        >= remaining_nonwolves - 1
    )

    return {
        "wolf_eliminated": eliminated_wolf,
        "nonwolf_eliminated": eliminated_nonwolf,
        "no_elimination": eliminated is None,
        "village_win": village_win,
        "wolf_win": wolf_win,
        "next_night_parity_risk": next_night_parity,
        "self_eliminated": (
            eliminated == parsed["own_seat"]
        ),
    }


# ============================================================
# MONTE CARLO VOTING ANALYSIS
# ============================================================

def simulate_voting(
    parsed,
    probabilities,
    commitments,
    *,
    simulations=1000,
    seed=42,
    commitment_strength=0.70,
    candidate_votes=None,
):

    if simulations < 1:
        raise ValueError(
            "simulations must be positive"
        )

    own_seat = parsed["own_seat"]

    living = sorted(set(parsed["alive"]))

    if own_seat not in living:
        return {
            "available": False,
            "reason": "Own player is not alive.",
        }

    configurations, weights = (
        configuration_distribution(parsed)
    )

    if not configurations:
        return {
            "available": False,
            "reason": "No feasible role configurations.",
        }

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
            "reason": "No candidate votes.",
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

    counters = {
        target: Counter()
        for target in candidate_votes
    }

    eliminated_counts = {
        target: Counter()
        for target in candidate_votes
    }

    sampled_configurations = rng.choices(
        configurations,
        weights=weights,
        k=simulations,
    )

    # Reuse distributions for repeated configurations
    # to reduce computation.

    distribution_cache = {}

    for configuration in sampled_configurations:

        other_votes = []

        for voter in living:

            if voter == own_seat:
                continue

            key = (configuration, voter)

            if key not in distribution_cache:

                distribution = build_vote_distribution(
                    voter,
                    parsed,
                    probabilities,
                    commitments,
                    configuration,
                    commitment_strength=commitment_strength,
                )

                distribution_cache[key] = (
                    list(distribution),
                    list(distribution.values()),
                )

            targets, vote_weights = (
                distribution_cache[key]
            )

            vote = rng.choices(
                targets,
                weights=vote_weights,
                k=1,
            )[0]

            other_votes.append(vote)

        # Common random numbers:
        # evaluate every possible own vote against
        # the same simulated votes of other players.

        for target in candidate_votes:

            eliminated = resolve_plurality(
                other_votes + [target]
            )

            eliminated_counts[target][
                eliminated
            ] += 1

            outcome = evaluate_elimination(
                parsed,
                configuration,
                eliminated,
                streak,
            )

            for field, value in outcome.items():

                counters[target][field] += int(
                    value
                )

    rankings = []

    is_wolf = parsed["own_role"] == "wolf"

    for target in candidate_votes:

        rates = {
            field: count / simulations

            for field, count
            in counters[target].items()
        }

        if is_wolf:

            score = (
                5.0 * rates["wolf_win"]
                - 5.0 * rates["village_win"]
                + rates["nonwolf_eliminated"]
                - rates["wolf_eliminated"]
                + 2.0 * rates["next_night_parity_risk"]
            )

        else:

            score = (
                5.0 * rates["village_win"]
                - 5.0 * rates["wolf_win"]
                + rates["wolf_eliminated"]
                - rates["nonwolf_eliminated"]
                - 2.0 * rates["next_night_parity_risk"]
            )

        outcomes = sorted(
            eliminated_counts[target].items(),
            key=lambda item: item[1],
            reverse=True,
        )

        rankings.append({
            "vote_target": target,

            "faction_utility": round(score, 4),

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
        key=lambda item: item["faction_utility"],
        reverse=True,
    )

    return {
        "available": True,

        "simulations": simulations,

        "possible_configurations": len(
            configurations
        ),

        "commitment_strength": commitment_strength,

        "rankings": rankings,

        "assumptions": [
            "Role configurations use existing "
            "uncalibrated historical vote weights.",

            "Stated commitments are uncertain "
            "and may change or be deceptive.",

            "Uncommitted votes use simplified "
            "faction-sensitive preferences.",

            "Current-agent suspicion is only "
            "a weak proxy for others' beliefs.",

            "Voter choices are conditionally "
            "independent within each simulation.",

            "Parity after the next night is "
            "conditional on a successful wolf kill.",

            "Utilities are heuristic preferences, "
            "not tournament win probabilities.",
        ],
    }
