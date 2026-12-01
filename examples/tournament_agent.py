
"""Unified tournament agent for Pokemon and Werewolf."""

from __future__ import annotations

import importlib
from dotenv import load_dotenv


POKEMON_AGENT = "examples.predictive_agent"
WEREWOLF_AGENT = "examples.werewolf_advanced_agent"


class TournamentAgent:

    def __init__(self):
        self._agents = {}
        self._active_agent = None

        print(
            "[tournament] Unified agent initialized",
            flush=True,
        )

    def _select_module(self, game_type):

        game_type = str(
            game_type or ""
        ).strip().lower()

        if game_type.startswith("pokemon"):
            return POKEMON_AGENT

        if game_type == "werewolf":
            return WEREWOLF_AGENT

        raise ValueError(
            f"Unsupported game: {game_type}"
        )

    def _get_agent(self, state, context):

        game_type = context.game_type

        module_name = self._select_module(
            game_type
        )

        session_id = state.raw.get("session_id")

        key = (
            session_id,
            game_type,
            context.seat_position,
        )

        if key not in self._agents:

            module = importlib.import_module(
                module_name
            )

            self._agents[key] = (
                module.create_agent()
            )

            print(
                f"[tournament] "
                f"Game={game_type} "
                f"Seat={context.seat_position} "
                f"Agent={module_name}",
                flush=True,
            )

        self._active_agent = self._agents[key]

        return self._active_agent

    def choose_action(self, state, context):

        agent = self._get_agent(state, context)

        return agent.choose_action(
            state, context
        )

    def choose_message(self, state, context):

        agent = self._get_agent(state, context)

        return agent.choose_message(
            state, context
        )

    def on_action_result(self, *args, **kwargs):

        if self._active_agent is None:
            return None

        callback = getattr(
            self._active_agent,
            "on_action_result",
            None,
        )

        if callback is not None:
            return callback(*args, **kwargs)

        return None


def create_agent():

    load_dotenv()

    return TournamentAgent()
