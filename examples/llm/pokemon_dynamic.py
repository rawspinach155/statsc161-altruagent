
"""Track dynamic Pokemon battle attributes from protocol history.

Uses only the current agent's legitimately observed
battle information.
"""

from __future__ import annotations

import re
from math import floor

from examples.llm.pokemon_stats import (
    normalize,
    apply_stat_stages,
)


from examples.llm.pokemon_identity import (
    PokemonIdentityResolver,
)


# ============================================================
# PROTOCOL PARSING
# ============================================================

def parse_actor(actor):

    position, separator, name = str(actor).partition(":")

    if not separator:
        return None, None

    side = position.strip()[:2]

    if side not in {"p1", "p2"}:
        return None, None

    return side, normalize(name)


def get_own_side(observation):

    for key in observation.get("team") or {}:

        side = str(key).split(":")[0].strip()

        if side in {"p1", "p2"}:
            return side

    return None


# ============================================================
# DYNAMIC BATTLE MEMORY
# ============================================================

class DynamicBattleState:

    def __init__(self, observation):

        self.turn = 0

        self.own_side = get_own_side(observation)

        self.opponent_side = {
            "p1": "p2",
            "p2": "p1",
        }.get(self.own_side)

        self.identity = PokemonIdentityResolver()

        self.positions = {}

        self.entry_turns = {}

        self.current_items = {}

        self.item_events = []

        self.abilities = {}

        self.activated_stats = {}

        self.last_moves = {}

        self.protect_attempts = {}

        self.reconstruct(
            observation.get("protocol_log") or []
        )

    def reconstruct(self, protocol_log):

        for line in protocol_log:

            if not isinstance(line, str):
                continue

            parts = line.split("|")

            if len(parts) < 2:
                continue

            event = parts[1]

            if event == "turn" and len(parts) >= 3:

                try:
                    self.turn = int(parts[2])
                except ValueError:
                    pass

                continue

            if len(parts) < 3:
                continue

            side, species = self.identity.process_event(
                parts
            )

            if side is None:
                continue

            key = (side, species)

            position = parts[2].split(":")[0].strip()

            # ----------------------------------------
            # SWITCHING AND FIELD ENTRY
            # ----------------------------------------

            if event in {"switch", "drag"}:

                previous = self.positions.get(position)

                if previous:

                    self.activated_stats.pop(
                        previous, None
                    )

                self.positions[position] = key

                self.entry_turns[key] = self.turn + 1

                self.activated_stats.pop(key, None)

                self.last_moves.pop(key, None)

                self.protect_attempts[key] = []

            # ----------------------------------------
            # ITEM EVENTS
            # ----------------------------------------

            elif event == "-enditem":

                removed_item = (
                    normalize(parts[3])
                    if len(parts) >= 4
                    else None
                )

                self.current_items[key] = ""

                self.item_events.append({
                    "turn": self.turn,
                    "pokemon": species,
                    "side": side,
                    "event": "item_removed",
                    "item": removed_item,
                })

            elif event == "-item" and len(parts) >= 4:

                item = normalize(parts[3])

                # Some item messages reveal a held item
                # rather than indicating acquisition.
                self.current_items[key] = item

                self.item_events.append({
                    "turn": self.turn,
                    "pokemon": species,
                    "side": side,
                    "event": "item_observed",
                    "item": item,
                })

            # ----------------------------------------
            # ABILITY REVEALS
            # ----------------------------------------

            elif event == "-ability" and len(parts) >= 4:

                self.abilities[key] = normalize(
                    parts[3]
                )

            # ----------------------------------------
            # PROTOSYNTHESIS AND QUARK DRIVE
            # ----------------------------------------

            elif event == "-start" and len(parts) >= 4:

                effect = normalize(parts[3])

                match = re.fullmatch(
                    r"(?:ability)?"
                    r"(protosynthesis|quarkdrive)"
                    r"(atk|def|spa|spd|spe)",
                    effect,
                )

                if match:

                    self.activated_stats[key] = {
                        "ability": match.group(1),
                        "stat": match.group(2),
                    }

            elif event == "-end" and len(parts) >= 4:

                effect = normalize(parts[3])

                if (
                    "protosynthesis" in effect
                    or "quarkdrive" in effect
                ):

                    self.activated_stats.pop(
                        key, None
                    )

            # ----------------------------------------
            # MOVE HISTORY
            # ----------------------------------------

            elif event == "move" and len(parts) >= 4:

                move_id = normalize(parts[3])

                self.last_moves[key] = {
                    "turn": self.turn,
                    "move": move_id,
                }

                if move_id in {
                    "protect",
                    "detect",
                    "spikyshield",
                    "kingsshield",
                    "banefulbunker",
                    "obstruct",
                    "silktrap",
                    "burningbulwark",
                }:

                    self.protect_attempts.setdefault(
                        key, []
                    ).append(self.turn)

            # ----------------------------------------
            # FAINTING
            # ----------------------------------------

            elif event == "faint":

                self.activated_stats.pop(key, None)

                self.positions.pop(position, None)

    def get_key(self, pokemon, opponent=False):

        side = (
            self.opponent_side
            if opponent
            else self.own_side
        )

        return (
            side,
            normalize(pokemon.get("species")),
        )

    def get_item(self, pokemon, opponent=False):

        key = self.get_key(pokemon, opponent)

        observed = pokemon.get("item")

        # Explicit current observation has priority.
        if observed == "":
            return ""

        observed = normalize(observed)

        if observed not in {
            "",
            "unknown",
            "unknownitem",
            "none",
        }:

            return observed

        return self.current_items.get(key)

    def get_ability(self, pokemon, opponent=False):

        observed = normalize(
            pokemon.get("ability")
        )

        if observed not in {
            "",
            "unknown",
            "unknownability",
        }:

            return observed

        key = self.get_key(pokemon, opponent)

        return self.abilities.get(key)

    def get_activated_stat(
        self, pokemon, opponent=False
    ):

        key = self.get_key(pokemon, opponent)

        return self.activated_stats.get(key)

    def first_turn_on_field(
        self, pokemon, opponent=False
    ):

        key = self.get_key(pokemon, opponent)

        entry_turn = self.entry_turns.get(key)

        if entry_turn is None:
            return None

        return self.turn == entry_turn

    def protect_streak(
        self, pokemon, opponent=False
    ):

        key = self.get_key(pokemon, opponent)

        attempts = set(
            self.protect_attempts.get(key, [])
        )

        streak = 0

        turn = self.turn - 1

        while turn in attempts:

            streak += 1

            turn -= 1

        return streak


# ============================================================
# EFFECTIVE SPEED
# ============================================================

def estimate_effective_speed(
    pokemon,
    observation,
    memory,
    dynamic,
    opponent=False,
):

    stats = memory.get_stats(pokemon)

    if stats is None:
        return None

    adjusted = apply_stat_stages(
        stats,
        pokemon.get("boosts"),
    )

    speed = adjusted["spe"]

    modifiers = []

    item = dynamic.get_item(
        pokemon, opponent
    )

    ability = dynamic.get_ability(
        pokemon, opponent
    )

    card = memory.get_card(
        pokemon.get("species")
    ) or {}

    # Use the observed draft configuration only when
    # the current battle information is unknown.
    if item is None:

        item = normalize(card.get("item"))

    if ability is None:

        ability = normalize(card.get("ability"))

    # ----------------------------------------
    # PROTOSYNTHESIS / QUARK DRIVE
    # ----------------------------------------

    activation = dynamic.get_activated_stat(
        pokemon, opponent
    )

    if activation and activation["stat"] == "spe":

        speed *= 1.5

        modifiers.append(
            activation["ability"] + ": x1.5"
        )

    # ----------------------------------------
    # ITEMS
    # ----------------------------------------

    if item == "choicescarf":

        speed *= 1.5

        modifiers.append("Choice Scarf: x1.5")

    if item in {"ironball", "machobrace"}:

        speed *= 0.5

        modifiers.append("Speed-reducing item: x0.5")

    # ----------------------------------------
    # WEATHER AND TERRAIN ABILITIES
    # ----------------------------------------

    weather = {
        normalize(key)
        for key in observation.get("weather") or {}
    }

    fields = {
        normalize(key)
        for key in observation.get("fields") or {}
    }

    weather_suppressed = any(
        normalize(p.get("ability"))
        in {"airlock", "cloudnine"}

        for p in (
            (observation.get("active_pokemon") or [])
            +
            (
                observation.get(
                    "opponent_active_pokemon"
                ) or []
            )
        )

        if p and not p.get("fainted")
    )

    weather_abilities = {
        "swiftswim": {"raindance", "primordialsea"},
        "chlorophyll": {"sunnyday", "desolateland"},
        "sandrush": {"sandstorm"},
        "slushrush": {"snow", "snowscape", "hail"},
    }

    if (
        not weather_suppressed
        and weather_abilities.get(
            ability, set()
        ) & weather
    ):

        speed *= 2

        modifiers.append(ability + ": x2")

    if (
        ability == "surgesurfer"
        and "electricterrain" in fields
    ):

        speed *= 2

        modifiers.append("Surge Surfer: x2")

    # ----------------------------------------
    # TAILWIND
    # ----------------------------------------

    condition_key = (
        "opponent_side_conditions"
        if opponent
        else "side_conditions"
    )

    conditions = {
        normalize(key)

        for key in (
            observation.get(condition_key) or {}
        )
    }

    if "tailwind" in conditions:

        speed *= 2

        modifiers.append("Tailwind: x2")

    # ----------------------------------------
    # PARALYSIS
    # ----------------------------------------

    if (
        normalize(pokemon.get("status"))
        in {"par", "paralysis"}
        and ability != "quickfeet"
    ):

        speed *= 0.5

        modifiers.append("Paralysis: x0.5")

    if (
        ability == "quickfeet"
        and pokemon.get("status")
    ):

        speed *= 1.5

        modifiers.append("Quick Feet: x1.5")

    return {
        "species": pokemon.get("species"),
        "opponent": opponent,

        "reconstructed_speed": stats["spe"],

        "stage_adjusted_speed": adjusted["spe"],

        "effective_speed": max(
            1, floor(speed)
        ),

        "item": item,

        "ability": ability,

        "modifiers": modifiers,

        "first_turn_on_field": (
            dynamic.first_turn_on_field(
                pokemon, opponent
            )
        ),

        "activated_stat": activation,

        "approximate": True,
    }


# ============================================================
# COMBINED SPEED ANALYSIS
# ============================================================

def analyze_dynamic_speed(
    observation,
    memory,
):

    dynamic = DynamicBattleState(
        observation
    )

    results = []

    for key, opponent in [
        ("active_pokemon", False),
        ("opponent_active_pokemon", True),
    ]:

        for pokemon in (
            observation.get(key) or []
        ):

            if not pokemon:
                continue

            if pokemon.get("fainted"):
                continue

            result = estimate_effective_speed(
                pokemon,
                observation,
                memory,
                dynamic,
                opponent=opponent,
            )

            if result:
                results.append(result)

    fields = {
        normalize(key)
        for key in observation.get("fields") or {}
    }

    trick_room = "trickroom" in fields

    results.sort(
        key=lambda result: result["effective_speed"],
        reverse=not trick_room,
    )

    return {
        "turn": observation.get("turn"),

        "trick_room_active": trick_room,

        "estimated_equal_priority_order": results,

        "item_events": dynamic.item_events,

        "note": (
            "Estimated ordering within the same "
            "priority bracket. Does not yet model "
            "every ability, item, speed tie, or "
            "mid-turn speed change."
        ),
    }
