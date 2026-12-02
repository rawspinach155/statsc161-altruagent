"""Uncertainty-aware village voting for Werewolf V6.

Evaluate voting actions under multiple assumptions
about the reliability of public role claims.

All utilities remain heuristic.
"""

from __future__ import annotations

from time import perf_counter

from examples.llm.werewolf_v6_joint_inference import (
    analyze_joint_inference,
)

from examples.llm.werewolf_v6_integrated_voting import (
    simulate_integrated_voting,
)


CLAIM_SCENARIOS = {
    "skeptical": 0.25,
    "primary": 0.75,
    "strong": 1.0,
}

DEFAULT_RISK_WEIGHT = 0.30
DEFAULT_SIMULATIONS = 1000
NEAR_OPTIMAL_MARGIN = 0.05


def simulate_robust_voting(
    parsed,
    memory,
    *,
    simulations=DEFAULT_SIMULATIONS,
    risk_weight=DEFAULT_RISK_WEIGHT,
    seed=42,
    near_optimal_margin=NEAR_OPTIMAL_MARGIN,
):

    started = perf_counter()

    if not 0 <= risk_weight <= 1:
        raise ValueError(
            "risk_weight must be between zero and one"
        )

    if parsed["own_role"] not in {
        "villager", "seer"
    }:

        return {
            "available": False,
            "reason": (
                "Robust voting is intended for "
                "village-aligned roles."
            ),
        }

    scenario_results = {}

    for name, strength in CLAIM_SCENARIOS.items():

        joint = analyze_joint_inference(
            parsed,
            memory,
            claim_strength=strength,
        )

        if not joint.get("available"):

            return {
                "available": False,
                "reason": (
                    f"Inference unavailable in {name}"
                ),
            }

        voting = simulate_integrated_voting(
            parsed,
            memory,
            joint_analysis=joint,
            simulations=simulations,
            seed=seed,
            claim_strength=strength,
        )

        if not voting.get("available"):

            return {
                "available": False,
                "reason": (
                    f"Voting unavailable in {name}"
                ),
            }

        scenario_results[name] = {
            "joint": joint,
            "voting": voting,
        }

    primary = scenario_results["primary"]

    by_target = {

        name: {
            row["vote_target"]: row

            for row in result[
                "voting"
            ]["rankings"]
        }

        for name, result
        in scenario_results.items()
    }

    targets = set(
        by_target["primary"]
    )

    assert all(
        set(rows) == targets
        for rows in by_target.values()
    ), "Scenario candidate mismatch"

    rankings = []

    for primary_row in primary["voting"]["rankings"]:

        target = primary_row["vote_target"]

        utilities = {

            name: rows[target]["faction_utility"]

            for name, rows in by_target.items()
        }

        primary_utility = utilities["primary"]

        worst_utility = min(
            utilities.values()
        )

        robust_utility = (
            (1 - risk_weight) * primary_utility
            + risk_weight * worst_utility
        )

        wolf_probabilities = {}

        seer_probabilities = {}

        if target is not None:

            for name, result in (
                scenario_results.items()
            ):

                probabilities = result[
                    "joint"
                ]["private_probabilities"][target]

                wolf_probabilities[name] = (
                    probabilities["wolf"]
                )

                seer_probabilities[name] = (
                    probabilities["seer"]
                )

        rankings.append({

            "vote_target": target,

            # Preserve original primary estimates.
            "primary_utility": primary_utility,

            "worst_scenario_utility": (
                worst_utility
            ),

            "robust_utility": round(
                robust_utility, 6
            ),

            "scenario_utilities": utilities,

            "wolf_probabilities": (
                wolf_probabilities
            ),

            "seer_probabilities": (
                seer_probabilities
            ),

            "primary_outcome_estimates": (
                primary_row["outcome_estimates"]
            ),

            "primary_likely_eliminations": (
                primary_row["most_likely_eliminations"]
            ),

        })

    rankings.sort(
        key=lambda row: row["robust_utility"],
        reverse=True,
    )

    best = rankings[0]["robust_utility"]

    near_optimal = [

        row["vote_target"]

        for row in rankings

        if best - row["robust_utility"]
        <= near_optimal_margin + 1e-9
    ]

    return {

        "available": True,

        "rankings": rankings,

        "near_optimal_targets": near_optimal,

        "risk_weight": risk_weight,

        "claim_scenarios": CLAIM_SCENARIOS.copy(),

        "simulations_per_scenario": simulations,

        "total_simulations": (
            simulations * len(CLAIM_SCENARIOS)
        ),

        "primary_joint_inference": primary["joint"],

        "primary_voting_analysis": primary["voting"],

        "elapsed_seconds": (
            perf_counter() - started
        ),

        "note": (
            "Robust utility combines primary utility "
            "with the worst modeled claim-trust scenario. "
            "Public claims remain unverified. "
            "Utilities are not game-win probabilities. "
            "Near-optimal alternatives are not "
            "statistical confidence intervals."
        ),
    }
