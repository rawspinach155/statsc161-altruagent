"""Sequential probability engine for multi-hit attacks.

Damage rolls can depend on the defender's changing
HP and the number of previous damaging hits.

This is not a complete Pokemon battle simulator.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_probability import (
    normalize_distribution,
    distribution_from_rolls,
    mix_distributions,
)


SUPPORTED_MULTI_HIT_MOVES = {
    "surgingstrikes",
    "scaleshot",
    "iciclespear",
}


def hit_count_distribution(
    move,
    item=None,
    ability=None,
):

    move_id = normalize(move)

    item = normalize(item)

    ability = normalize(ability)

    if move_id == "surgingstrikes":

        return {3: 1.0}

    if move_id not in {
        "scaleshot",
        "iciclespear",
    }:

        return None

    if ability == "skilllink":

        return {5: 1.0}

    if item == "loadeddice":

        return {
            4: 0.5,
            5: 0.5,
        }

    return {
        2: 0.35,
        3: 0.35,
        4: 0.15,
        5: 0.15,
    }


def guaranteed_critical_hit(
    move,
    defender_ability=None,
):

    if normalize(defender_ability) in {
        "battlearmor",
        "shellarmor",
    }:

        return False

    return normalize(move) == "surgingstrikes"


def sequential_hit_distribution(
    *,
    hit_counts,
    initial_hp,
    max_hp,
    rolls_for_state,
    focus_sash=False,
    sturdy=False,
):

    """Return total HP lost conditional on connecting.

    rolls_for_state receives:

        remaining_hp
        previous_damaging_hits

    and returns equally probable damage rolls.

    A fainted target receives no additional hits.
    Actual HP loss is capped at initial HP.
    """

    if not 0 < initial_hp <= max_hp:

        raise ValueError("Invalid initial HP")

    hit_counts = normalize_distribution(
        hit_counts
    )

    if any(count < 1 for count in hit_counts):

        raise ValueError("Invalid hit count")

    @lru_cache(maxsize=None)
    def damage_outcomes(hp, hits):

        return distribution_from_rolls(
            rolls_for_state(hp, hits)
        )

    # State:
    # remaining HP, sash consumed, damaging hits.
    states = {
        (initial_hp, False, 0): 1.0
    }

    results_by_count = {}

    for hit_number in range(
        1, max(hit_counts) + 1
    ):

        next_states = defaultdict(float)

        for state, state_probability in states.items():

            hp, sash_consumed, hits = state

            if hp <= 0:

                next_states[state] += (
                    state_probability
                )

                continue

            outcomes = damage_outcomes(
                hp, hits
            )

            for damage, probability in outcomes.items():

                actual_damage = min(
                    hp, damage
                )

                consumed = sash_consumed

                if (
                    actual_damage >= hp
                    and hp == max_hp
                ):

                    if sturdy:

                        actual_damage = max(
                            0, hp - 1
                        )

                    elif (
                        focus_sash
                        and not sash_consumed
                    ):

                        actual_damage = max(
                            0, hp - 1
                        )

                        consumed = True

                remaining = hp - actual_damage

                damaging_hits = (
                    hits
                    + int(actual_damage > 0)
                )

                new_state = (
                    remaining,
                    consumed,
                    damaging_hits,
                )

                next_states[new_state] += (
                    state_probability
                    * probability
                )

        states = dict(next_states)

        if hit_number in hit_counts:

            damage_distribution = defaultdict(float)

            for state, probability in states.items():

                remaining_hp = state[0]

                damage_distribution[
                    initial_hp - remaining_hp
                ] += probability

            results_by_count[hit_number] = (
                normalize_distribution(
                    damage_distribution
                )
            )

    return mix_distributions([
        (
            results_by_count[count],
            probability,
        )

        for count, probability in hit_counts.items()
    ])
