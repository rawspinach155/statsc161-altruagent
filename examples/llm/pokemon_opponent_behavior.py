"""Adaptive opponent behavior from observed battle history.

Uses only public protocol events from the current
agent's current match.

Behavior estimates are heuristic, not calibrated
opponent action probabilities.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_dynamic import (
    get_own_side,
)

from examples.llm.pokemon_identity import (
    PokemonIdentityResolver,
)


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


class OpponentBehavior:

    def __init__(self, observation):

        self.own_side = get_own_side(
            observation
        )

        self.opponent_side = {
            "p1": "p2",
            "p2": "p1",
        }.get(self.own_side)

        self.identity = PokemonIdentityResolver()

        self.turn = 0

        self.moves = defaultdict(list)

        self.entries = defaultdict(list)

        self.protection_successes = (
            defaultdict(list)
        )

        self.protection_failures = (
            defaultdict(list)
        )

        self.blocked_attacks = (
            defaultdict(list)
        )

        self.available = (
            self.opponent_side is not None
        )

        if self.available:

            self.reconstruct(
                observation.get(
                    "protocol_log"
                ) or []
            )

    def reconstruct(self, protocol_log):

        for line in protocol_log:

            if not isinstance(line, str):
                continue

            parts = line.split("|")

            if len(parts) < 3:
                continue

            event = parts[1]

            if event == "turn":

                try:
                    self.turn = int(parts[2])
                except ValueError:
                    pass

                continue

            side, species = self.identity.process_event(
                parts
            )

            if side != self.opponent_side:
                continue

            if not species:
                continue

            # Preserve full-match history.
            # A switch does not erase prior behavior.

            if event in {"switch", "drag"}:

                self.entries[species].append(
                    self.turn
                )

            elif (
                event == "move"
                and len(parts) >= 4
            ):

                move = normalize(parts[3])

                target_side = None
                target_species = None

                if len(parts) >= 5:

                    (
                        target_side,
                        target_species,
                    ) = self.identity.resolve(parts[4])

                self.moves[species].append({
                    "turn": self.turn,
                    "move": move,
                    "target_side": target_side,
                    "target": target_species,
                })

            elif (
                event == "-singleturn"
                and len(parts) >= 4
            ):

                effect = normalize(parts[3])

                if (
                    effect in PROTECTION_MOVES
                    or effect.removeprefix("move")
                    in PROTECTION_MOVES
                ):

                    self.protection_successes[
                        species
                    ].append(self.turn)

            elif (
                event == "-activate"
                and len(parts) >= 4
            ):

                effect = normalize(parts[3])

                if (
                    effect in PROTECTION_MOVES
                    or effect.removeprefix("move")
                    in PROTECTION_MOVES
                ):

                    self.blocked_attacks[
                        species
                    ].append(self.turn)

            elif event == "-fail":

                history = self.moves.get(
                    species, []
                )

                if history:

                    previous = history[-1]

                    if (
                        previous["turn"] == self.turn
                        and previous["move"]
                        in PROTECTION_MOVES
                    ):

                        self.protection_failures[
                            species
                        ].append(self.turn)

    def summarize(self, species):

        species = normalize(species)

        history = self.moves.get(
            species, []
        )

        # Only use completed previous turns.
        # Do not include unresolved current-turn events.

        completed = [
            record

            for record in history

            if record["turn"] < self.turn
        ]

        recent = completed[-6:]

        protect_moves = [

            record

            for record in completed

            if record["move"]
            in PROTECTION_MOVES
        ]

        recent_protect = [

            record

            for record in recent

            if record["move"]
            in PROTECTION_MOVES
        ]

        n = len(completed)
        k = len(protect_moves)

        recent_n = len(recent)
        recent_k = len(recent_protect)

        # Illustrative Beta(1, 4) smoothing.
        # Avoid extreme estimates from small samples.

        overall_rate = (
            (k + 1) / (n + 5)
        )

        recent_rate = (
            (recent_k + 1)
            / (recent_n + 5)
        )

        blended_rate = (
            0.4 * overall_rate
            + 0.6 * recent_rate
        )

        # Detect observed transitions between
        # consecutive turns without crossing
        # a switch or field-entry gap.

        transitions = {
            "after_protect": {
                "protect": 0,
                "total": 0,
            },
            "after_other": {
                "protect": 0,
                "total": 0,
            },
        }

        entries = self.entries.get(
            species, []
        )

        for previous, current in zip(
            completed,
            completed[1:],
        ):

            if (
                current["turn"]
                != previous["turn"] + 1
            ):
                continue

            if any(
                previous["turn"]
                <= entry
                < current["turn"]
                for entry in entries
            ):
                continue

            group = (
                "after_protect"
                if previous["move"]
                in PROTECTION_MOVES
                else "after_other"
            )

            transitions[group]["total"] += 1

            if current["move"] in PROTECTION_MOVES:

                transitions[group]["protect"] += 1

        last = (
            completed[-1]
            if completed
            else None
        )

        current_streak = 0

        expected_turn = self.turn - 1

        for record in reversed(completed):

            if record["turn"] != expected_turn:
                break

            if record["move"] not in PROTECTION_MOVES:
                break

            if any(
                record["turn"] <= entry
                < self.turn
                for entry in entries
            ):
                break

            current_streak += 1

            expected_turn -= 1

        blocked = [

            turn

            for turn in self.blocked_attacks.get(
                species, []
            )

            if turn < self.turn
        ]

        successes = {

            turn

            for turn in self.protection_successes.get(
                species, []
            )

            if turn < self.turn
        }

        failures = {

            turn

            for turn in self.protection_failures.get(
                species, []
            )

            if turn < self.turn
        }

        return {

            "species": species,

            "observed_moves": n,

            "protect_attempts": k,

            "recent_observed_moves": recent_n,

            "recent_protect_attempts": recent_k,

            "protect_revealed": k > 0,

            "observed_protect_rate": (
                round(k / n, 4)
                if n
                else None
            ),

            "smoothed_protect_rate": round(
                blended_rate, 4
            ),

            "consecutive_protect_attempts": (
                current_streak
            ),

            "conditional_success_estimate": round(
                (1 / 3) ** current_streak,
                4,
            ),

            "last_move": (
                last["move"] if last else None
            ),

            "last_move_turn": (
                last["turn"] if last else None
            ),

            "observed_protect_success_turns": (
                len(successes)
            ),

            "observed_protect_failure_turns": (
                len(failures)
            ),

            "observed_blocked_attacks": len(
                blocked
            ),

            "transitions": transitions,

            "recent_moves": [
                record["move"]
                for record in recent
            ],
        }

    def summarize_active(self, observation):

        if not self.available:
            return {}

        return {

            normalize(pokemon.get("species")):
                self.summarize(
                    pokemon.get("species")
                )

            for pokemon in (
                observation.get(
                    "opponent_active_pokemon"
                ) or []
            )

            if isinstance(pokemon, dict)
            and pokemon.get("species")
            and not pokemon.get("fainted")
            and pokemon.get(
                "current_hp_fraction", 1.0
            ) != 0
        }
