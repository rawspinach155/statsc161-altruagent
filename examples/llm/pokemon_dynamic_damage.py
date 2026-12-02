"""Cached damage recalculation for simulated Pokemon turns.

Each cache belongs to one battle observation and draft
memory. It must not be reused across battle decisions.

Damage estimates remain approximate.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_damage import (
    estimate_damage,
)

from examples.llm.pokemon_moves import (
    get_move_metadata,
)

from examples.llm.pokemon_simulated_observation import (
    reconstruct_observation,
)


class DynamicDamageEstimator:

    def __init__(
        self,
        observation,
        memory,
        max_cache_entries=20000,
    ):

        self.observation = deepcopy(observation)

        self.memory = memory

        self.max_cache_entries = max_cache_entries

        self.cache = {}

        self.metrics = Counter()


    def state_signature(
        self,
        combatants,
        field,
    ):

        signature = []

        for identifier, pokemon in sorted(
            combatants.items()
        ):

            signature.append((
                identifier,

                pokemon.get("species"),

                pokemon["hp"],

                pokemon["max_hp"],

                pokemon["fainted"],

                pokemon.get("item"),

                pokemon.get("ability"),

                pokemon.get("status"),

                tuple(
                    pokemon.get("types") or []
                ),

                tuple(sorted(
                    (
                        pokemon.get("boosts")
                        or {}
                    ).items()
                )),
            ))

        field = field or {}

        return (
            tuple(signature),

            bool(
                field.get("trick_room")
            ),

            tuple(sorted(
                field.get("tailwind_sides")
                or []
            )),
        )


    def resolve_move(self, action, attacker):

        move_id = normalize(
            action.get("move")
        )

        # Prefer actual server-provided move metadata
        # for allied actions.

        if attacker["side"] == "ally":

            slot = action.get("slot")

            if slot is not None:

                moves = self.observation.get(
                    "available_moves"
                ) or []

                if slot < len(moves):

                    for move in moves[slot] or []:

                        if normalize(
                            move.get("id")
                        ) == move_id:

                            return move

        # Opponent actions use our move database.

        return get_move_metadata(move_id)


    def calculate(
        self,
        action,
        target_id,
        combatants,
        field=None,
    ):

        self.metrics["requests"] += 1

        actor_id = action["actor"]

        attacker = combatants[actor_id]

        defender = combatants[target_id]

        if attacker["fainted"] or defender["fainted"]:

            self.metrics["unavailable"] += 1

            return None

        move = self.resolve_move(
            action,
            attacker,
        )

        if move is None:

            self.metrics["unavailable"] += 1

            return None

        target_type = str(
            move.get("target", "")
        ).upper()

        spread = False

        if target_type in {
            "ALL_ADJACENT",
            "ALL_ADJACENT_FOES",
        }:

            affected = [

                pokemon

                for identifier, pokemon
                in combatants.items()

                if identifier != actor_id

                and not pokemon["fainted"]

                and (
                    target_type == "ALL_ADJACENT"

                    or pokemon["side"]
                    != attacker["side"]
                )
            ]

            spread = len(affected) > 1

        key = (
            actor_id,

            target_id,

            json.dumps(
                move,
                sort_keys=True,
            ),

            spread,

            self.state_signature(
                combatants,
                field,
            ),
        )

        if key in self.cache:

            self.metrics["cache_hits"] += 1

            return self.cache[key]

        self.metrics["cache_misses"] += 1

        observation = reconstruct_observation(
            self.observation,

            combatants,

            field=field,
        )

        def get_pokemon(identifier):

            is_opponent = identifier.startswith(
                "enemy"
            )

            prefix = (
                "enemy" if is_opponent else "ally"
            )

            slot = int(
                identifier[len(prefix):]
            )

            observation_key = (
                "opponent_active_pokemon"
                if is_opponent
                else "active_pokemon"
            )

            return observation[
                observation_key
            ][slot]

        attacking_pokemon = get_pokemon(
            actor_id
        )

        defending_pokemon = get_pokemon(
            target_id
        )

        result = estimate_damage(
            attacking_pokemon,

            defending_pokemon,

            move,

            observation,

            self.memory,

            attacker_is_opponent=(
                attacker["side"] == "opponent"
            ),

            defender_is_opponent=(
                defender["side"] == "opponent"
            ),

            spread=spread,
        )

        if result is None:

            self.metrics["unavailable"] += 1

        elif (
            result["target_current_hp"]
            != defender["hp"]

            or result["target_max_hp"]
            != defender["max_hp"]
        ):

            self.metrics["hp_mismatch"] += 1

            result = None

        if len(self.cache) < self.max_cache_entries:

            self.cache[key] = result

        return result


    def summary(self):

        requests = self.metrics["requests"]

        hits = self.metrics["cache_hits"]

        return {
            "requests": requests,

            "cache_hits": hits,

            "cache_misses": (
                self.metrics["cache_misses"]
            ),

            "cache_hit_rate": round(
                hits / max(1, requests),
                4,
            ),

            "unavailable": (
                self.metrics["unavailable"]
            ),

            "hp_mismatch": (
                self.metrics["hp_mismatch"]
            ),

            "cache_entries": len(self.cache),
        }
