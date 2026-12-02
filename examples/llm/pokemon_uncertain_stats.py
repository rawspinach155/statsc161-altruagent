"""Hypothetical stat scenarios for missing opponent cards.

Use only current-match information and visible base stats.
Hypothetical configurations must never enter observed
draft memory.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from examples.llm.pokemon_stats import (
    STAT_NAMES,
    normalize,
    reconstruct_stats,
)


SCENARIOS = (
    "fast",
    "powerful",
    "bulky",
)


def infer_level(memory):

    levels = [
        card.get("level")
        for card in memory.cards.values()
        if isinstance(card.get("level"), int)
        and not isinstance(card.get("level"), bool)
        and 1 <= card["level"] <= 100
    ]

    if not levels:
        return None

    counts = Counter(levels)

    level, count = counts.most_common(1)[0]

    # Only use a level when all observed cards agree.
    if count != len(levels):
        return None

    return level


def valid_base_stats(pokemon):

    base = pokemon.get("base_stats") or {}

    return all(
        isinstance(base.get(stat), int)
        and not isinstance(base.get(stat), bool)
        and base[stat] > 0
        for stat in STAT_NAMES
    )


def find_missing_opponents(observation, memory):

    missing = []

    for pokemon in (
        observation.get("opponent_active_pokemon")
        or []
    ):

        if not pokemon or pokemon.get("fainted"):
            continue

        if memory.get_stats(pokemon) is not None:
            continue

        missing.append(pokemon)

    return missing


def make_stat_card(pokemon, level, scenario):

    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario}"
        )

    if not valid_base_stats(pokemon):
        return None

    species = normalize(
        pokemon.get("species")
    )

    if not species:
        return None

    base = pokemon["base_stats"]

    physical = base["atk"] >= base["spa"]

    offense = "atk" if physical else "spa"

    offensive_nature = (
        "adamant" if physical else "modest"
    )

    speed_nature = (
        "jolly" if physical else "timid"
    )

    weaker_defense = (
        "def"
        if base["def"] <= base["spd"]
        else "spd"
    )

    if scenario == "fast":

        nature = speed_nature

        evs = {
            "hp": 4,
            offense: 252,
            "spe": 252,
        }

    elif scenario == "powerful":

        nature = offensive_nature

        evs = {
            "hp": 4,
            offense: 252,
            "spe": 252,
        }

    else:

        nature = offensive_nature

        evs = {
            "hp": 252,
            offense: 252,
            weaker_defense: 4,
        }

    assert sum(evs.values()) <= 510

    return {
        "species": species,
        "level": level,
        "nature": nature,
        "evs": evs,
        "ivs": {},

        # Only revealed moves are included here.
        # Unrevealed action hypotheses are handled
        # separately by the uncertain search layer.
        "moves": list(
            pokemon.get("moves") or []
        ),

        # Do not guess a specific hidden item.
        "item": "",

        # Use only the currently visible ability.
        "ability": normalize(
            pokemon.get("ability")
        ),

        "hypothetical": True,
        "scenario": scenario,
        "source": (
            "Visible base stats and assumed training"
        ),
    }


def build_scenario_memories(observation, memory):

    missing = find_missing_opponents(
        observation,
        memory,
    )

    if not missing:

        return {
            "available": False,
            "reason": "No missing opponent stats.",
            "scenarios": [],
        }

    level = infer_level(memory)

    if level is None:

        return {
            "available": False,
            "reason": (
                "Cannot establish a consistent "
                "current-match level assumption."
            ),
            "scenarios": [],
        }

    # Do not invent statistics for missing allies.
    for pokemon in (
        observation.get("active_pokemon")
        or []
    ):

        if not pokemon or pokemon.get("fainted"):
            continue

        if memory.get_stats(pokemon) is None:

            return {
                "available": False,
                "reason": "Missing allied stats.",
                "scenarios": [],
            }

    species_ids = [
        normalize(pokemon.get("species"))
        for pokemon in missing
    ]

    # Existing memory is species-indexed.
    # Refuse duplicate-species identity ambiguity.
    living = [
        normalize(pokemon.get("species"))

        for key in (
            "active_pokemon",
            "opponent_active_pokemon",
        )

        for pokemon in observation.get(key) or []

        if pokemon and not pokemon.get("fainted")
    ]

    if any(
        living.count(species) != 1
        for species in species_ids
    ):

        return {
            "available": False,
            "reason": (
                "Ambiguous active species identity."
            ),
            "scenarios": [],
        }

    scenarios = []

    for scenario in SCENARIOS:

        temporary = deepcopy(memory)

        estimates = {}

        for pokemon in missing:

            card = make_stat_card(
                pokemon,
                level,
                scenario,
            )

            if card is None:

                return {
                    "available": False,
                    "reason": (
                        "Insufficient visible base stats."
                    ),
                    "scenarios": [],
                }

            species = card["species"]

            # Override only the temporary copy.
            temporary.ambiguous_species.discard(
                species
            )

            temporary.cards[species] = card

            stats = reconstruct_stats(
                pokemon,
                card,
            )

            if stats is None:

                return {
                    "available": False,
                    "reason": (
                        "Hypothetical reconstruction failed."
                    ),
                    "scenarios": [],
                }

            estimates[species] = {
                "stats": stats,
                "nature": card["nature"],
                "evs": card["evs"],
                "level": level,
                "held_item_unknown": (
                    normalize(pokemon.get("item"))
                    in {"unknown", "unknownitem"}
                    or pokemon.get("item") is None
                ),
                "revealed_moves": card["moves"],
            }

        scenarios.append({
            "name": scenario,
            "memory": temporary,
            "estimates": estimates,
        })

    return {
        "available": True,
        "estimated_species": species_ids,
        "assumed_level": level,
        "scenarios": scenarios,
        "assumptions": [
            "Stat scenarios are hypothetical.",
            "Level inferred from observed cards.",
            "Unspecified IVs assumed to be 31.",
            "Unknown items are not reconstructed.",
            "Unrevealed moves remain unknown.",
            "Scenarios are not calibrated probabilities.",
        ],
    }
