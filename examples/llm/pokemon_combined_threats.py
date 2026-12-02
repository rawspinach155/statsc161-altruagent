"""Combined incoming damage analysis for Pokemon doubles.

Evaluates attacks from different opposing Pokemon
against the same allied target.

Results are conditional on both selected attacks
executing. They are not opponent action probabilities.
"""

from __future__ import annotations

from itertools import combinations

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_joint import (
    attack_distribution,
    combine_distributions,
    summarize_joint_distribution,
)


SEQUENTIAL_DAMAGE_MOVES = {
    "ruination",
    "superfang",
    "eruption",
    "waterspout",
    "dragonenergy",
    "surgingstrikes",
    "scaleshot",
    "iciclespear",
    "knockoff",
}


def sequential_dependency(first, second):

    moves = {
        normalize(first["move"]),
        normalize(second["move"]),
    }

    if "suckerpunch" in moves:

        return "Conditional attack"

    if moves & SEQUENTIAL_DAMAGE_MOVES:

        return "Sequential damage dependency"

    notes = " ".join(
        first.get("notes", [])
        + second.get("notes", [])
    ).lower()

    for mechanic in (
        "focus sash",
        "sturdy",
        "multiscale",
        "stamina",
    ):

        if mechanic in notes:

            return (
                "Changing defensive state: "
                + mechanic
            )

    return None


def analyze_combined_incoming(
    opponent_analysis,
    observation=None,
):

    observation = observation or {}

    threats = opponent_analysis.get(
        "attack_threats"
    ) or []

    targets = {}

    for pokemon in (
        observation.get("active_pokemon") or []
    ):

        if isinstance(pokemon, dict):

            targets[pokemon.get("species")] = pokemon

    results = []

    skipped = []

    for first, second in combinations(
        threats, 2
    ):

        # One opponent cannot select two moves
        # during the same turn.
        if first["opponent"] == second["opponent"]:

            continue

        # This analysis evaluates concentrated
        # damage against one allied Pokemon.
        if first["target"] != second["target"]:

            continue

        if first["target_hp"] != second["target_hp"]:

            continue

        dependency = sequential_dependency(
            first, second
        )

        target = targets.get(
            first["target"], {}
        )

        ability = normalize(
            target.get("ability")
        )

        item = normalize(
            target.get("item")
        )

        if ability in {
            "multiscale",
            "shadowshield",
            "stamina",
            "sturdy",
        }:

            dependency = (
                "Changing defensive ability"
            )

        if item == "focussash":

            dependency = (
                "Sequential Focus Sash"
            )

        if dependency:

            skipped.append({
                "target": first["target"],

                "attacks": [
                    [
                        first["opponent"],
                        first["move"],
                    ],
                    [
                        second["opponent"],
                        second["move"],
                    ],
                ],

                "reason": dependency,
            })

            continue

        first_damage = first.get(
            "damage_result"
        )

        second_damage = second.get(
            "damage_result"
        )

        if (
            first_damage is None
            or second_damage is None
        ):

            continue

        combined = combine_distributions(
            attack_distribution(first_damage),
            attack_distribution(second_damage),
        )

        summary = summarize_joint_distribution(
            combined,
            first["target_hp"],
        )

        individual_ko = max(
            first_damage[
                "estimated_ko_probability"
            ],

            second_damage[
                "estimated_ko_probability"
            ],
        )

        additional_ko = max(
            0.0,
            summary["ko_probability"]
            - individual_ko,
        )

        both_before_normal = (
            first.get(
                "moves_before_normal_attack"
            ) == 1.0

            and second.get(
                "moves_before_normal_attack"
            ) == 1.0
        )

        result = {
            "target": first["target"],

            "target_hp": first["target_hp"],

            "opponent_1": first["opponent"],

            "move_1": first["move"],

            "opponent_2": second["opponent"],

            "move_2": second["move"],

            "individual_ko_probabilities": [
                first_damage[
                    "estimated_ko_probability"
                ],

                second_damage[
                    "estimated_ko_probability"
                ],
            ],

            "combined_ko_probability": (
                summary["ko_probability"]
            ),

            "additional_ko_probability": round(
                additional_ko, 4
            ),

            "expected_useful_damage": (
                summary["expected_useful_damage"]
            ),

            "both_before_normal_attack": (
                both_before_normal
            ),

            "conditional": True,
        }

        results.append(result)

    results.sort(
        key=lambda entry: (
            entry[
                "combined_ko_probability"
            ],

            entry[
                "both_before_normal_attack"
            ],

            entry[
                "additional_ko_probability"
            ],

            entry[
                "expected_useful_damage"
            ] / max(1, entry["target_hp"]),
        ),

        reverse=True,
    )

    concentration_risks = [

        result

        for result in results

        if (
            result[
                "combined_ko_probability"
            ] >= 0.5

            and result[
                "additional_ko_probability"
            ] >= 0.2
        )
    ]

    return {
        "combinations_evaluated": len(results),

        "top_combined_threats": results[:8],

        "concentrated_ko_risks": (
            concentration_risks[:6]
        ),

        "skipped_combinations": skipped,

        "note": (
            "These are possible opposing attack "
            "combinations, not predicted selection "
            "probabilities. Assumes both moves "
            "execute against the same target. "
            "Speed warnings assume a normal-priority "
            "allied action."
        ),
    }
