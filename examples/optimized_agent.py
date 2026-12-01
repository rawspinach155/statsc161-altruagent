
"""Optimized competitive Pokemon agent.

Extends AnalyticalAgent with:
- Showdown battle history parsing
- Pokemon entry-turn tracking
- Fake Out eligibility tracking
- Consecutive Protect tracking
- Revealed opponent move memory
- Trick Room and Tailwind awareness
- Speed control strategy

No additional LLM API requests are required.
"""

from __future__ import annotations

from dataclasses import replace

from dotenv import load_dotenv

from examples.analytical_agent import (
    AnalyticalAgent,
    normalize,
    get_types,
    is_alive,
)

from examples.llm.providers import provider_from_env


# ============================================================
# CONSTANTS
# ============================================================

PROTECTION_MOVES = {
    "protect",
    "detect",
    "spikyshield",
    "kingsshield",
    "banefulbunker",
    "obstruct",
    "silktrap",
    "burningbulwark",
}

FIRST_TURN_MOVES = {
    "fakeout",
    "firstimpression",
}


# ============================================================
# BATTLE PROTOCOL HELPERS
# ============================================================

def parse_actor(actor):
    """Parse an actor such as 'p1a: Flutter Mane'."""

    position, separator, name = str(actor).partition(":")

    if not separator:
        return None, None, None

    position = position.strip()

    side = position[:2]

    if side not in {"p1", "p2"}:
        return None, None, None

    return position, side, normalize(name)


def get_own_side(observation):
    """Identify our Showdown side using the team dictionary."""

    team = observation.get("team") or {}

    for key in team:

        side = str(key).split(":")[0].strip()

        if side in {"p1", "p2"}:
            return side

    return None


# ============================================================
# STRUCTURED BATTLE MEMORY
# ============================================================

class BattleMemory:

    def __init__(self):

        self.current_turn = 0

        # Current occupants of Showdown battle positions.
        self.positions = {}

        # First actionable turn since entering battle.
        self.entry_turns = {}

        # Moves observed during the current field appearance.
        self.appearance_moves = {}

        # Moves revealed across the entire battle.
        self.revealed_moves = {}

        # Most recent observed move for each Pokemon.
        self.last_moves = {}

        self.recent_events = []

    def reconstruct(self, protocol_log):
        """Rebuild memory from the actual battle history."""

        self.__init__()

        for line in protocol_log:

            if not isinstance(line, str):
                continue

            parts = line.split("|")

            if len(parts) < 2:
                continue

            event = parts[1]

            # Actual battle turn.
            if event == "turn" and len(parts) >= 3:

                try:
                    self.current_turn = int(parts[2])
                except ValueError:
                    continue

            # Pokemon entering or being forced into battle.
            elif event in {"switch", "drag"}:

                if len(parts) < 4:
                    continue

                position, side, species = parse_actor(
                    parts[2]
                )

                if species is None:
                    continue

                key = (side, species)

                self.positions[position] = key

                # Initial leads enter before turn 1.
                # Later switches normally act on the next turn.
                self.entry_turns[key] = (
                    self.current_turn + 1
                )

                self.appearance_moves[key] = []

                self.last_moves.pop(key, None)

                self.recent_events.append({
                    "turn": self.current_turn,
                    "event": "switch",
                    "side": side,
                    "species": species,
                })

            # Moves that actually reached execution.
            elif event == "move":

                if len(parts) < 4:
                    continue

                position, side, species = parse_actor(
                    parts[2]
                )

                if species is None:
                    continue

                key = (side, species)

                move_id = normalize(parts[3])

                record = {
                    "turn": self.current_turn,
                    "move": move_id,
                    "target": (
                        parts[4]
                        if len(parts) > 4
                        else None
                    ),
                }

                self.appearance_moves.setdefault(
                    key, []
                ).append(record)

                self.revealed_moves.setdefault(
                    key, set()
                ).add(move_id)

                self.last_moves[key] = record

                self.recent_events.append({
                    "turn": self.current_turn,
                    "event": "move_attempt",
                    "side": side,
                    "species": species,
                    "move": move_id,
                })

            # Pokemon unable to execute an action.
            elif event == "cant":

                if len(parts) < 4:
                    continue

                position, side, species = parse_actor(
                    parts[2]
                )

                if species is None:
                    continue

                self.recent_events.append({
                    "turn": self.current_turn,
                    "event": "cannot_move",
                    "side": side,
                    "species": species,
                    "reason": parts[3],
                })

            # Fainting events.
            elif event == "faint":

                if len(parts) < 3:
                    continue

                position, side, species = parse_actor(
                    parts[2]
                )

                if species is None:
                    continue

                self.positions.pop(position, None)

                self.recent_events.append({
                    "turn": self.current_turn,
                    "event": "faint",
                    "side": side,
                    "species": species,
                })

            # Failed moves.
            elif event == "-fail":

                if len(parts) < 3:
                    continue

                position, side, species = parse_actor(
                    parts[2]
                )

                if species is None:
                    continue

                key = (side, species)

                previous = self.last_moves.get(key)

                self.recent_events.append({
                    "turn": self.current_turn,
                    "event": "failed_move",
                    "side": side,
                    "species": species,
                    "move": (
                        previous.get("move")
                        if previous
                        and previous.get("turn")
                        == self.current_turn
                        else None
                    ),
                })

    def get_first_turn_status(
        self,
        side,
        species,
        current_turn,
    ):
        """Estimate first-turn move eligibility."""

        key = (side, normalize(species))

        entry_turn = self.entry_turns.get(key)

        if entry_turn is None:
            return None

        return current_turn == entry_turn

    def get_protect_streak(
        self,
        side,
        species,
        current_turn,
    ):
        """Count observed consecutive protection attempts."""

        key = (side, normalize(species))

        history = self.appearance_moves.get(
            key, []
        )

        moves_by_turn = {
            record["turn"]: record["move"]
            for record in history
        }

        streak = 0

        turn = current_turn - 1

        while (
            moves_by_turn.get(turn)
            in PROTECTION_MOVES
        ):

            streak += 1
            turn -= 1

        return streak

    def get_pokemon_memory(
        self,
        side,
        species,
        current_turn,
    ):

        key = (side, normalize(species))

        entry_turn = self.entry_turns.get(key)

        turns_on_field = None

        if entry_turn is not None:

            turns_on_field = max(
                0,
                current_turn - entry_turn + 1,
            )

        first_turn = self.get_first_turn_status(
            side,
            species,
            current_turn,
        )

        protect_streak = self.get_protect_streak(
            side,
            species,
            current_turn,
        )

        protect_probability = (
            round((1 / 3) ** protect_streak, 4)
        )

        return {
            "species": species,
            "entry_turn": entry_turn,
            "turns_on_field": turns_on_field,
            "first_turn_after_entry": first_turn,
            "fake_out_eligible": first_turn,
            "consecutive_protect_attempts": (
                protect_streak
            ),
            "approx_next_protect_probability": (
                protect_probability
            ),
            "last_observed_move": (
                self.last_moves.get(key)
            ),
            "revealed_moves": sorted(
                self.revealed_moves.get(
                    key, set()
                )
            ),
        }


# ============================================================
# FIELD AND SPEED CONTROL ANALYSIS
# ============================================================

def condition_details(
    conditions,
    condition_name,
    current_turn,
    duration,
):
    """Estimate remaining duration of a field condition."""

    conditions = conditions or {}

    normalized_conditions = {
        normalize(key): value
        for key, value in conditions.items()
    }

    name = normalize(condition_name)

    if name not in normalized_conditions:

        return {
            "active": False,
            "estimated_turns_remaining": 0,
        }

    start_turn = normalized_conditions[name]

    remaining = None

    if (
        isinstance(start_turn, int)
        and not isinstance(start_turn, bool)
    ):

        remaining = max(
            0,
            min(
                duration,
                duration - (
                    current_turn - start_turn
                ),
            ),
        )

    return {
        "active": True,
        "start_turn": start_turn,
        "estimated_turns_remaining": remaining,
    }


def analyze_speed_control(observation):

    turn = observation.get("turn", 0)

    fields = observation.get("fields") or {}

    own_conditions = (
        observation.get("side_conditions") or {}
    )

    enemy_conditions = (
        observation.get(
            "opponent_side_conditions"
        ) or {}
    )

    trick_room = condition_details(
        fields,
        "trickroom",
        turn,
        5,
    )

    own_tailwind = condition_details(
        own_conditions,
        "tailwind",
        turn,
        4,
    )

    opponent_tailwind = condition_details(
        enemy_conditions,
        "tailwind",
        turn,
        4,
    )

    recommendations = []

    if trick_room["active"]:

        recommendations.extend([
            "Trick Room is active. Slower Pokemon "
            "normally move before faster Pokemon "
            "within the same priority bracket.",

            "Avoid setting Tailwind merely to increase "
            "Speed while Trick Room is active.",

            "Use priority attacks, bulky Pokemon, "
            "disruption or safe switching to survive "
            "until Trick Room expires.",

            "Do not repeatedly use Protect without "
            "considering its declining reliability.",
        ])

    elif own_tailwind["active"]:

        recommendations.append(
            "Your Tailwind is active. Exploit the "
            "temporary Speed advantage with offensive "
            "pressure before it expires."
        )

    elif opponent_tailwind["active"]:

        recommendations.append(
            "Opponent Tailwind is active. Consider "
            "speed control, priority attacks or "
            "defensive positioning."
        )

    return {
        "trick_room": trick_room,
        "own_tailwind": own_tailwind,
        "opponent_tailwind": opponent_tailwind,
        "recommendations": recommendations,
    }


# ============================================================
# MOVE USABILITY WARNINGS
# ============================================================

def analyze_move_warnings(
    observation,
    memory,
    own_side,
):

    turn = observation.get("turn", 0)

    allies = (
        observation.get("active_pokemon") or []
    )

    available_moves = (
        observation.get("available_moves") or []
    )

    forced_switch = any(
        observation.get("force_switch") or []
    )

    warnings = []

    # Forced-switch decisions are not normal turns.
    if forced_switch:
        return warnings

    for slot, pokemon in enumerate(allies):

        if not is_alive(pokemon):
            continue

        if slot >= len(available_moves):
            continue

        species = pokemon.get("species")

        pokemon_memory = (
            memory.get_pokemon_memory(
                own_side,
                species,
                turn,
            )
        )

        for move in available_moves[slot] or []:

            move_id = normalize(move.get("id"))

            # Fake Out and First Impression only work
            # on the first actionable turn after entry.
            if move_id in FIRST_TURN_MOVES:

                if (
                    pokemon_memory[
                        "first_turn_after_entry"
                    ] is False
                ):

                    warnings.append({
                        "slot": slot,
                        "species": species,
                        "move": move_id,
                        "severity": "high",
                        "warning": (
                            "This move normally fails "
                            "because this Pokemon has "
                            "already spent a battle "
                            "turn on the field."
                        ),
                    })

            # Warn about repeated Protect attempts.
            if move_id in PROTECTION_MOVES:

                streak = pokemon_memory[
                    "consecutive_protect_attempts"
                ]

                if streak >= 1:

                    warnings.append({
                        "slot": slot,
                        "species": species,
                        "move": move_id,
                        "severity": (
                            "high"
                            if streak >= 2
                            else "medium"
                        ),
                        "consecutive_attempts": (
                            streak
                        ),
                        "approx_success_probability": (
                            pokemon_memory[
                                "approx_next_protect_probability"
                            ]
                        ),
                        "warning": (
                            "Repeated protection attempts "
                            "may have a significantly "
                            "reduced success rate."
                        ),
                    })

    return warnings


# ============================================================
# SPEED ESTIMATES
# ============================================================

def estimate_speed(pokemon, tailwind=False):
    """Approximate relative Speed using known base stats."""

    base_speed = (
        pokemon.get("base_stats") or {}
    ).get("spe")

    if not base_speed:
        return None

    boosts = pokemon.get("boosts") or {}

    stage = int(boosts.get("spe", 0) or 0)

    stage = max(-6, min(6, stage))

    if stage >= 0:

        multiplier = (2 + stage) / 2

    else:

        multiplier = 2 / (2 - stage)

    speed = base_speed * multiplier

    if tailwind:
        speed *= 2

    if normalize(pokemon.get("status")) in {
        "par",
        "paralysis",
    }:

        speed *= 0.5

    return round(speed, 2)


def analyze_relative_speed(
    observation,
    speed_control,
):

    allies = (
        observation.get("active_pokemon") or []
    )

    opponents = (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    )

    own_tailwind = speed_control[
        "own_tailwind"
    ]["active"]

    opponent_tailwind = speed_control[
        "opponent_tailwind"
    ]["active"]

    trick_room = speed_control[
        "trick_room"
    ]["active"]

    estimates = []

    for side, pokemon_list, tailwind in [
        ("ally", allies, own_tailwind),
        ("opponent", opponents, opponent_tailwind),
    ]:

        for pokemon in pokemon_list:

            if not is_alive(pokemon):
                continue

            speed = estimate_speed(
                pokemon,
                tailwind,
            )

            if speed is None:
                continue

            estimates.append({
                "side": side,
                "species": pokemon.get("species"),
                "relative_speed_score": speed,
            })

    estimates.sort(
        key=lambda p: p["relative_speed_score"],
        reverse=not trick_room,
    )

    return {
        "approx_order_with_equal_priority": (
            estimates
        ),
        "trick_room_active": trick_room,
        "note": (
            "Approximate ranking based on base Speed, "
            "stat stages, paralysis and Tailwind. "
            "Actual EVs, nature, items, abilities, "
            "priority and speed ties may change "
            "the real move order."
        ),
    }


# ============================================================
# COMBINED BATTLE MEMORY ANALYSIS
# ============================================================

def analyze_battle_memory(observation):

    protocol_log = (
        observation.get("protocol_log") or []
    )

    memory = BattleMemory()

    memory.reconstruct(protocol_log)

    turn = observation.get("turn", 0)

    own_side = get_own_side(observation)

    opponent_side = {
        "p1": "p2",
        "p2": "p1",
    }.get(own_side)

    allies = (
        observation.get("active_pokemon") or []
    )

    opponents = (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    )

    ally_memory = []

    for pokemon in allies:

        if not is_alive(pokemon):
            continue

        ally_memory.append(
            memory.get_pokemon_memory(
                own_side,
                pokemon.get("species"),
                turn,
            )
        )

    opponent_memory = []

    for pokemon in opponents:

        if not is_alive(pokemon):
            continue

        opponent_memory.append(
            memory.get_pokemon_memory(
                opponent_side,
                pokemon.get("species"),
                turn,
            )
        )

    speed_control = analyze_speed_control(
        observation
    )

    return {
        "current_turn": turn,

        "forced_switch_decision": any(
            observation.get("force_switch") or []
        ),

        "own_showdown_side": own_side,

        "ally_memory": ally_memory,

        "opponent_memory": opponent_memory,

        "move_warnings": analyze_move_warnings(
            observation,
            memory,
            own_side,
        ),

        "speed_control": speed_control,

        "relative_speed": analyze_relative_speed(
            observation,
            speed_control,
        ),

        "recent_battle_events": (
            memory.recent_events[-12:]
        ),

        "protocol_events_available": (
            len(protocol_log)
        ),
    }


# ============================================================
# ADDITIONAL STRATEGIC INSTRUCTIONS
# ============================================================

MEMORY_STRATEGY = """
You receive structured battle memory reconstructed from
the actual Pokemon Showdown battle history.

Use this information together with the numerical
offensive analysis.

MOVE MEMORY:
- Avoid Fake Out and First Impression when the memory
  indicates that their first-turn requirement is not met.
- A null first-turn status means eligibility is unknown.
- Repeated Protect attempts can fail with increasing
  probability. Do not rely on repeated Protect as a
  guaranteed defensive strategy.
- Consider the opponent's previously revealed moves.
- Do not assume that unrevealed moves are unavailable.
- A logged move attempt does not guarantee that it
  succeeded.

SPEED CONTROL:
- Check whether Trick Room is active BEFORE evaluating
  Speed advantage or setting Tailwind.
- Priority brackets still apply during Trick Room.
- Anticipate when Trick Room or Tailwind will expire.
- Treat the relative Speed ordering as an estimate,
  not an exact prediction.
- When opposing speed control makes your team vulnerable,
  consider disruption, safe switching, priority moves,
  defensive positioning or removing the setter.

BATTLE POSITIONING:
- Coordinate both active Pokemon's decisions.
- Avoid unnecessary friendly fire.
- Avoid redundant attacks when one Pokemon can reliably
  secure the knockout.
- Consider opponent Protect and switching possibilities.
- Preserve valuable Pokemon when doing so improves the
  probability of winning.
- Forced-switch decisions are not ordinary battle turns.

LEGAL ACTIONS:
- Always follow the server-provided legal options.
- The numerical analysis and warnings supplement your
  strategic judgment; they do not replace it.
- Follow the required JSON response schema exactly.
"""


# ============================================================
# OPTIMIZED AGENT
# ============================================================

class OptimizedAgent(AnalyticalAgent):

    def _ask(
        self,
        choice,
        state,
        context,
        *,
        counter,
    ):

        game_type = context.game_type or ""

        if (
            game_type.startswith("pokemon")
            and state.phase == "moving"
        ):

            observation = (
                state.raw.get("observation") or {}
            )

            try:

                battle_memory = (
                    analyze_battle_memory(
                        observation
                    )
                )

                choice = replace(
                    choice,
                    prompt={
                        **choice.prompt,
                        "battle_memory": battle_memory,
                        "memory_strategy": MEMORY_STRATEGY,
                    },
                )

                warnings = battle_memory.get(
                    "move_warnings", []
                )

                self._log(
                    "[memory] "
                    f"Turn {observation.get('turn')}: "
                    f"{len(warnings)} move warning(s)"
                )

                for warning in warnings:

                    self._log(
                        "[memory] "
                        f"{warning['species']} / "
                        f"{warning['move']}: "
                        f"{warning['warning']}"
                    )

                speed_control = battle_memory[
                    "speed_control"
                ]

                if speed_control[
                    "trick_room"
                ]["active"]:

                    self._log(
                        "[memory] Trick Room active"
                    )

                if speed_control[
                    "own_tailwind"
                ]["active"]:

                    self._log(
                        "[memory] Our Tailwind active"
                    )

                if speed_control[
                    "opponent_tailwind"
                ]["active"]:

                    self._log(
                        "[memory] Opponent Tailwind active"
                    )

            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
            ) as exc:

                self._log(
                    "[memory] Could not reconstruct "
                    f"battle history: {type(exc).__name__}"
                )

        # AnalyticalAgent still provides offensive
        # calculations and legal target correction.
        return super()._ask(
            choice,
            state,
            context,
            counter=counter,
        )


# ============================================================
# AGENT ENTRY POINT
# ============================================================

def create_agent():

    load_dotenv()

    return OptimizedAgent(
        provider_from_env()
    )
