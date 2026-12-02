"""Reusable discrete probability distributions for battle simulation.

Distributions map integer damage outcomes to probabilities.
"""

from __future__ import annotations

from collections import defaultdict
from math import isfinite


def normalize_distribution(distribution):

    cleaned = {}

    for damage, probability in distribution.items():

        damage = int(damage)
        probability = float(probability)

        if damage < 0:

            raise ValueError("Negative damage outcome")

        if not isfinite(probability) or probability < 0:

            raise ValueError("Invalid probability")

        if probability > 0:

            cleaned[damage] = (
                cleaned.get(damage, 0.0)
                + probability
            )

    total = sum(cleaned.values())

    if total <= 0 or not isfinite(total):

        raise ValueError("Empty or invalid distribution")

    return {
        damage: probability / total

        for damage, probability in sorted(
            cleaned.items()
        )
    }


def distribution_from_rolls(rolls):

    if not rolls:

        raise ValueError("No damage rolls supplied")

    distribution = defaultdict(float)

    probability = 1.0 / len(rolls)

    for damage in rolls:

        distribution[damage] += probability

    return normalize_distribution(
        distribution
    )


def convolve(first, second):

    combined = defaultdict(float)

    for damage_a, probability_a in first.items():

        for damage_b, probability_b in second.items():

            combined[damage_a + damage_b] += (
                probability_a * probability_b
            )

    return normalize_distribution(combined)


def repeated_hits(single_hit, hit_count):

    if (
        not isinstance(hit_count, int)
        or hit_count < 1
    ):

        raise ValueError("Invalid hit count")

    single_hit = normalize_distribution(
        single_hit
    )

    result = {0: 1.0}

    for _ in range(hit_count):

        result = convolve(
            result,
            single_hit,
        )

    return result


def mix_distributions(weighted_distributions):

    combined = defaultdict(float)

    for distribution, weight in weighted_distributions:

        weight = float(weight)

        if not isfinite(weight) or weight < 0:

            raise ValueError("Invalid mixture weight")

        if weight == 0:
            continue

        distribution = normalize_distribution(
            distribution
        )

        for damage, probability in distribution.items():

            combined[damage] += (
                weight * probability
            )

    return normalize_distribution(combined)


def apply_accuracy(distribution, accuracy):

    accuracy = float(accuracy)

    if not isfinite(accuracy):

        raise ValueError("Invalid accuracy")

    accuracy = max(0.0, min(1.0, accuracy))

    distribution = normalize_distribution(
        distribution
    )

    result = defaultdict(float)

    result[0] += 1.0 - accuracy

    for damage, probability in distribution.items():

        result[damage] += (
            probability * accuracy
        )

    return normalize_distribution(result)


def summarize_probability_distribution(
    distribution,
    target_hp,
):

    if target_hp <= 0:

        raise ValueError("Target must have positive HP")

    distribution = normalize_distribution(
        distribution
    )

    expected_damage = sum(
        damage * probability

        for damage, probability in distribution.items()
    )

    expected_useful = sum(
        min(damage, target_hp) * probability

        for damage, probability in distribution.items()
    )

    expected_excess = sum(
        max(0, damage - target_hp) * probability

        for damage, probability in distribution.items()
    )

    ko_probability = sum(
        probability

        for damage, probability in distribution.items()

        if damage >= target_hp
    )

    return {
        "minimum_damage": min(distribution),

        "maximum_damage": max(distribution),

        "expected_damage": round(expected_damage, 2),

        "expected_useful_damage": round(
            expected_useful, 2
        ),

        "expected_excess_damage": round(
            expected_excess, 2
        ),

        "ko_probability": round(
            ko_probability, 4
        ),

        "survival_probability": round(
            1.0 - ko_probability, 4
        ),

        "probability_mass": sum(
            distribution.values()
        ),

        "unique_outcomes": len(distribution),
    }
