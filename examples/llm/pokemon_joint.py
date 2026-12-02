
"""Joint damage analysis for Pokemon doubles.

Combines approximate attack distributions without
requiring additional LLM requests.

Results are conditional on both Pokemon being able
to execute their selected attacks.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_probability import (
    normalize_distribution,
    apply_accuracy,
)


# ============================================================
# PROBABILITY DISTRIBUTIONS
# ============================================================

def attack_distribution(result):

    # Weighted damage probabilities are conditional
    # on the attack successfully connecting.
    weighted = result.get(
        "damage_distribution_given_hit"
    )

    if weighted is not None:

        conditional = normalize_distribution(
            weighted
        )

        return apply_accuracy(
            conditional,
            result["accuracy"],
        )

    # Preserve legacy single-hit predictions.
    rolls = result["damage_rolls"]

    if not rolls:
        raise ValueError("Empty damage distribution")

    accuracy = max(
        0.0,
        min(1.0, result["accuracy"]),
    )

    distribution = defaultdict(float)

    # Probability of missing.
    distribution[0] += 1 - accuracy

    # Probability of each successful damage roll.
    probability = accuracy / len(rolls)

    for damage in rolls:

        distribution[damage] += probability

    return dict(distribution)


def combine_distributions(first, second):

    combined = defaultdict(float)

    for damage_a, probability_a in first.items():

        for damage_b, probability_b in second.items():

            combined[
                damage_a + damage_b
            ] += (
                probability_a * probability_b
            )

    return dict(combined)


def summarize_joint_distribution(
    distribution,
    target_hp,
):

    if target_hp <= 0:
        raise ValueError(
            "Target must have positive HP"
        )

    total_probability = sum(
        distribution.values()
    )

    if abs(total_probability - 1.0) > 1e-6:

        raise ValueError(
            "Invalid probability distribution"
        )

    ko_probability = sum(
        probability

        for damage, probability
        in distribution.items()

        if damage >= target_hp
    )

    expected_damage = sum(
        damage * probability

        for damage, probability
        in distribution.items()
    )

    useful_damage = sum(
        min(damage, target_hp) * probability

        for damage, probability
        in distribution.items()
    )

    excess_damage = sum(
        max(0, damage - target_hp) * probability

        for damage, probability
        in distribution.items()
    )

    return {
        "ko_probability": round(
            ko_probability, 4
        ),

        "expected_damage": round(
            expected_damage, 2
        ),

        "expected_useful_damage": round(
            useful_damage, 2
        ),

        "expected_excess_damage": round(
            excess_damage, 2
        ),

        "target_hp": target_hp,
    }


# ============================================================
# COMBINE TWO ATTACKS
# ============================================================

def analyze_attack_pair(first, second):

    if first["defender"] != second["defender"]:

        raise ValueError(
            "Both attacks must target the same Pokemon"
        )

    if first["slot"] == second["slot"]:

        raise ValueError(
            "Attacks must come from different slots"
        )

    if (
        first["target_current_hp"]
        != second["target_current_hp"]
    ):

        raise ValueError(
            "Inconsistent target HP"
        )

    target_hp = first[
        "target_current_hp"
    ]

    combined = combine_distributions(
        attack_distribution(first),
        attack_distribution(second),
    )

    result = summarize_joint_distribution(
        combined,
        target_hp,
    )

    first_ko = first[
        "estimated_ko_probability"
    ]

    second_ko = second[
        "estimated_ko_probability"
    ]

    additional_ko_probability = max(
        0.0,

        result["ko_probability"]
        - max(first_ko, second_ko),
    )

    result.update({
        "target": first["defender"],

        "slot_0_move": first["move"],

        "slot_1_move": second["move"],

        "slot_0_pokemon": first["attacker"],

        "slot_1_pokemon": second["attacker"],

        "slot_0_ko_probability": first_ko,

        "slot_1_ko_probability": second_ko,

        "additional_ko_probability": round(
            additional_ko_probability, 4
        ),

        "focus_fire_value": round(
            100 * additional_ko_probability,
            2,
        ),

        "conditional": True,

        "notes": [
            "Assumes both moves can execute.",
            "Assumes target remains exposed.",
            "Damage rolls and misses are independent.",
            "Does not simulate changing defensive "
            "stats or item consumption between hits.",
            "Excess damage does not account for "
            "automatic retargeting.",
        ],
    })

    return result


# ============================================================
# FOCUS FIRE ANALYSIS
# ============================================================

def analyze_focus_fire(damage_options):

    first_slot = [
        result

        for result in damage_options

        if result["slot"] == 0
    ]

    second_slot = [
        result

        for result in damage_options

        if result["slot"] == 1
    ]

    combinations = []

    skipped = []

    for first, second in product(
        first_slot,
        second_slot,
    ):

        if (
            first["defender"]
            != second["defender"]
        ):

            continue

        moves = {
            normalize(first["move"]),
            normalize(second["move"]),
        }

        # Conditional attacks require information
        # about the target's selected action.
        if "suckerpunch" in moves:

            skipped.append({
                "target": first["defender"],
                "moves": sorted(moves),
                "reason": "Conditional Sucker Punch",
            })

            continue

        # Multi-hit attacks may change defensive
        # conditions before a teammate's move executes.
        if moves & {
            "surgingstrikes",
            "scaleshot",
            "iciclespear",
        }:

            skipped.append({
                "target": first["defender"],
                "moves": sorted(moves),
                "reason": "Sequential multi-hit damage",
            })

            continue

        # These attacks depend on HP at execution time.
        # Static independent convolution may be misleading.
        if moves & {
            "ruination",
            "superfang",
            "eruption",
            "waterspout",
            "dragonenergy",
        }:

            skipped.append({
                "target": first["defender"],
                "moves": sorted(moves),
                "reason": "Sequential HP-dependent damage",
            })

            continue

        # Focus Sash, Sturdy and similar mechanics
        # cannot be modeled accurately by convolving
        # two independent single-hit predictions.
        combined_notes = " ".join(
            first.get("notes", [])
            + second.get("notes", [])
        ).lower()

        if (
            "focus sash" in combined_notes
            or "sturdy" in combined_notes
        ):

            skipped.append({
                "target": first["defender"],
                "moves": sorted(moves),
                "reason": (
                    "Sequential survival mechanic"
                ),
            })

            continue

        combinations.append(
            analyze_attack_pair(
                first,
                second,
            )
        )

    combinations.sort(
        key=lambda result: (
            result["additional_ko_probability"],
            result["ko_probability"],
            result["expected_useful_damage"],
            -result["expected_excess_damage"],
        ),

        reverse=True,
    )

    useful_focus_fire = [

        result

        for result in combinations

        if result[
            "additional_ko_probability"
        ] >= 0.15
    ]

    redundant_focus_fire = [

        result

        for result in combinations

        if (
            max(
                result["slot_0_ko_probability"],
                result["slot_1_ko_probability"],
            ) >= 0.8

            and result[
                "additional_ko_probability"
            ] <= 0.15
        )
    ]

    return {
        "combinations_evaluated": len(combinations),

        "top_combinations": combinations[:8],

        "useful_focus_fire": useful_focus_fire[:5],

        "potentially_redundant_focus_fire": (
            redundant_focus_fire[:5]
        ),

        "skipped_combinations": skipped,

        "note": (
            "These are conditional joint damage "
            "estimates, not full-turn simulations. "
            "Account for priority, disruption, "
            "Protect, switching and redirection."
        ),
    }
