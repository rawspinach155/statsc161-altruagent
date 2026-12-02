"""Hypothetical opponent moves for incomplete draft information.

These are tactical stress-test assumptions, not recovered
or confirmed opponent moves.

Never modify observed draft memory.
"""

from __future__ import annotations

from copy import deepcopy

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_moves import (
    get_move_metadata,
)


# General strategic hypotheses, not historical
# tournament card configurations.
SPECIES_HYPOTHESES = {
    "chienpao": [
        "iciclecrash",
        "crunch",
        "sacredsword",
        "protect",
    ],

    "fluttermane": [
        "moonblast",
        "shadowball",
        "icywind",
        "protect",
    ],

    "incineroar": [
        "fakeout",
        "flareblitz",
        "knockoff",
        "protect",
    ],

    "gyarados": [
        "waterfall",
        "earthquake",
        "taunt",
        "protect",
    ],
}


def build_move_hypotheses(pokemon):

    species = normalize(
        pokemon.get("species")
    )

    revealed = list(dict.fromkeys(
        normalize(move)

        for move in pokemon.get("moves") or []

        if normalize(move)
    ))

    proposals = SPECIES_HYPOTHESES.get(
        species, []
    )

    hypothetical = []

    unsupported = []

    # Preserve all revealed moves.
    candidates = list(revealed)

    # A complete revealed moveset leaves
    # no room for additional hypothetical moves.
    remaining = max(
        0, 4 - len(revealed)
    )

    for move in proposals:

        if move in candidates:
            continue

        if remaining <= 0:
            break

        if get_move_metadata(move) is None:

            unsupported.append(move)

            continue

        candidates.append(move)

        hypothetical.append(move)

        remaining -= 1

    supported = [

        move

        for move in candidates

        if get_move_metadata(move) is not None
    ]

    has_attack = any(

        normalize(
            get_move_metadata(move).get(
                "category"
            )
        ) in {"physical", "special"}

        for move in supported
    )

    return {
        "species": species,

        "revealed_moves": revealed,

        "hypothetical_moves": hypothetical,

        "candidate_moves": candidates,

        "supported_moves": supported,

        "unsupported_hypotheses": unsupported,

        "has_offensive_hypothesis": has_attack,

        "available": (
            bool(supported) and has_attack
        ),

        "note": (
            "Hypothetical moves are plausible "
            "risk scenarios, not confirmed movesets."
        ),
    }


def attach_move_hypotheses(
    observation,
    scenario_result,
):

    if not scenario_result.get("available"):

        return scenario_result

    # Copy again so the original scenario
    # memories are not modified.
    result = deepcopy(scenario_result)

    estimated = set(
        result["estimated_species"]
    )

    reports = {}

    for pokemon in (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    ):

        if not pokemon or pokemon.get("fainted"):
            continue

        species = normalize(
            pokemon.get("species")
        )

        if species not in estimated:
            continue

        report = build_move_hypotheses(
            pokemon
        )

        reports[species] = report

        if not report["available"]:

            return {
                "available": False,

                "reason": (
                    "Insufficient opponent action "
                    f"hypotheses for {species}."
                ),

                "estimated_species": (
                    result["estimated_species"]
                ),

                "move_hypotheses": reports,

                "scenarios": [],
            }

        for scenario in result["scenarios"]:

            memory = scenario["memory"]

            card = memory.cards[species]

            assert card.get("hypothetical")

            card["moves"] = list(
                report["candidate_moves"]
            )

            card["revealed_moves"] = list(
                report["revealed_moves"]
            )

            card["hypothetical_moves"] = list(
                report["hypothetical_moves"]
            )

    result["move_hypotheses"] = reports

    result["assumptions"].append(
        "Unrevealed move hypotheses are "
        "not confirmed opponent actions."
    )

    return result
