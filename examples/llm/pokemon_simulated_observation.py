"""Reconstruct battle observations from simulated state.

Provides updated HP, boosts, abilities, items, and
field conditions for dynamic damage estimation.
"""

from __future__ import annotations

from copy import deepcopy

from examples.llm.pokemon_stats import normalize


def reconstruct_pokemon(combatant):

    original = combatant.get(
        "original_observation"
    )

    if original is None:

        raise ValueError(
            "Missing original Pokemon observation"
        )

    pokemon = deepcopy(original)

    hp = combatant["hp"]

    max_hp = combatant["max_hp"]

    fraction = hp / max_hp

    pokemon["current_hp_fraction"] = fraction

    if combatant["side"] == "opponent":

        # Preserve the normalized opponent HP
        # representation used by the server.
        pokemon["max_hp"] = 100

        pokemon["current_hp"] = round(
            fraction * 100
        )

    else:

        pokemon["current_hp"] = hp

        pokemon["max_hp"] = max_hp

    pokemon["fainted"] = combatant["fainted"]

    pokemon["active"] = True

    pokemon["boosts"] = deepcopy(
        combatant["boosts"]
    )

    pokemon["ability"] = combatant["ability"]

    pokemon["item"] = combatant["item"]

    pokemon["status"] = combatant["status"]

    pokemon["types"] = [
        value.upper()

        for value in combatant["types"]
    ]

    return pokemon


def reconstruct_observation(
    original_observation,
    combatants,
    field=None,
):

    observation = deepcopy(
        original_observation
    )

    # Preserve positions, including empty slots.
    for key, prefix in [
        ("active_pokemon", "ally"),

        ("opponent_active_pokemon", "enemy"),
    ]:

        originals = (
            original_observation.get(key)
            or []
        )

        updated = []

        for slot, original in enumerate(
            originals
        ):

            identifier = f"{prefix}{slot}"

            combatant = combatants.get(
                identifier
            )

            if combatant is None:

                updated.append(
                    deepcopy(original)
                )

            else:

                updated.append(
                    reconstruct_pokemon(
                        combatant
                    )
                )

        observation[key] = updated

    if field is not None:

        fields = dict(
            observation.get("fields") or {}
        )

        fields = {
            key: value

            for key, value in fields.items()

            if normalize(key) != "trickroom"
        }

        if field.get("trick_room"):

            fields["TRICK_ROOM"] = (
                next(
                    (
                        value

                        for key, value in (
                            original_observation.get(
                                "fields"
                            ) or {}
                        ).items()

                        if normalize(key) == "trickroom"
                    ),
                    1,
                )
            )

        observation["fields"] = fields

        tailwind_sides = set(
            field.get("tailwind_sides") or []
        )

        for side, key in [
            ("ally", "side_conditions"),

            ("opponent", "opponent_side_conditions"),
        ]:

            conditions = dict(
                observation.get(key) or {}
            )

            conditions = {
                name: value

                for name, value in (
                    conditions.items()
                )

                if normalize(name) != "tailwind"
            }

            if side in tailwind_sides:

                conditions["TAILWIND"] = 1

            observation[key] = conditions

    return observation
