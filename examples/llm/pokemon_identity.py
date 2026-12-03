"""Resolve Pokemon protocol actor identities.

Uses only visible protocol information from the
current agent's current battle.

No historical card recovery or hidden information.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.pokemon_stats import normalize


def parse_protocol_actor(actor):

    position, separator, name = str(actor).partition(":")

    if not separator:
        return None, None, None

    position = position.strip()

    side = position[:2]

    if side not in {"p1", "p2"}:
        return None, None, None

    name = normalize(name)

    if not name:
        return None, None, None

    return side, position, name


class PokemonIdentityResolver:

    def __init__(self):

        # Current identity occupying each battle slot.
        self.positions = {}

        # Previously observed identities associated
        # with a name on a particular side.
        self.aliases = defaultdict(set)

        self.mismatches = []

        self.ambiguous_lookups = 0

    def observe_switch(self, actor, details):

        side, position, name = parse_protocol_actor(
            actor
        )

        if side is None:
            return None, None

        species = normalize(
            str(details).split(",")[0]
        )

        if not species:
            species = name

        self.positions[position] = {
            "side": side,
            "name": name,
            "species": species,
        }

        self.aliases[(side, name)].add(species)

        if name != species:

            self.mismatches.append({
                "side": side,
                "position": position,
                "actor_name": name,
                "species": species,
            })

        return side, species

    def resolve(self, actor):

        side, position, name = parse_protocol_actor(
            actor
        )

        if side is None:
            return None, None

        # Prefer the currently observed occupant
        # when its actor name matches.
        current = self.positions.get(position)

        if current is not None:

            if name in {
                current["name"],
                current["species"],
            }:

                return side, current["species"]

        # Otherwise use an unambiguous alias
        # observed on this same side.
        possibilities = self.aliases.get(
            (side, name), set()
        )

        if len(possibilities) == 1:

            return side, next(iter(possibilities))

        if len(possibilities) > 1:

            self.ambiguous_lookups += 1

        # Never guess between ambiguous identities.
        return side, name

    def process_event(self, parts):

        if len(parts) < 3:
            return None, None

        event = parts[1]

        if (
            event in {"switch", "drag"}
            and len(parts) >= 4
        ):

            return self.observe_switch(
                parts[2],
                parts[3],
            )

        side, species = self.resolve(parts[2])

        if event == "faint":

            _, position, name = parse_protocol_actor(
                parts[2]
            )

            current = self.positions.get(position)

            if (
                current is not None
                and name in {
                    current["name"],
                    current["species"],
                }
            ):

                self.positions.pop(position, None)

        return side, species

    def summary(self):

        return {

            "active_positions": len(
                self.positions
            ),

            "observed_aliases": len(
                self.aliases
            ),

            "identity_mismatches": len(
                self.mismatches
            ),

            "ambiguous_lookups": (
                self.ambiguous_lookups
            ),
        }
