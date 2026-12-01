
"""Werewolf observation collection agent.

Captures private role information, public game history,
legal actions, and every discussion decision.

Uses the starter Werewolf strategy without intentionally
changing its gameplay.
"""

from __future__ import annotations

import json
import re

from pathlib import Path

from dotenv import load_dotenv

from examples.llm_agent import LLMAgent
from examples.llm.providers import provider_from_env

from examples.werewolf_llm_agent import (
    StrategyProvider,
    STRATEGY_FILE,
)


OUTPUT_DIR = Path(
    "debug_observations/werewolf"
)


# ============================================================
# OBSERVATION PARSING
# ============================================================

def extract_role(observation):

    """Extract the role from a Werewolf observation."""

    if isinstance(observation, dict):

        role = observation.get("role")

        if isinstance(role, str):

            role = role.strip().lower()

            if role in {"wolf", "werewolf"}:
                return "wolf"

            if role in {"seer", "villager"}:
                return role

        observation = observation.get(
            "value",
            observation.get("text", ""),
        )

    if not isinstance(observation, str):
        return "unknown"

    match = re.search(
        r"Your role:\s*(WEREWOLF|WOLF|SEER|VILLAGER)\b",
        observation,
        flags=re.IGNORECASE,
    )

    if not match:
        return "unknown"

    role = match.group(1).lower()

    if role == "werewolf":
        return "wolf"

    return role


# ============================================================
# DEBUG AGENT
# ============================================================

class WerewolfDebugAgent(LLMAgent):

    def __init__(self, provider):

        super().__init__(provider)

        self._debug_decision_number = 0

    def save_observation(
        self,
        state,
        context,
        decision_type,
    ):

        if context.game_type != "werewolf":
            return

        raw = state.raw

        observation = raw.get(
            "observation",
            "",
        )

        game_state = raw.get(
            "game_state"
        ) or {}

        if not isinstance(game_state, dict):
            game_state = {}

        session_id = str(
            raw.get("session_id")
            or "unknown_session"
        )

        seat = context.seat_position

        role = extract_role(
            observation
        )

        engine_phase = game_state.get(
            "phase"
        )

        day = game_state.get(
            "day",
            "unknown",
        )

        version = getattr(
            state,
            "state_version",
            raw.get("state_version"),
        )

        # Save every decision, including multiple
        # messages within the same state version.
        self._debug_decision_number += 1

        directory = (
            OUTPUT_DIR
            / session_id
            / f"seat_{seat}"
        )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        legal_actions = []

        for action in (
            state.legal_actions or []
        ):

            legal_actions.append({
                "action_id": getattr(
                    action,
                    "action_id",
                    None,
                ),

                "label": getattr(
                    action,
                    "label",
                    None,
                ),

                "input": getattr(
                    action,
                    "input",
                    None,
                ),
            })

        players = raw.get(
            "players"
        ) or []

        seat_mapping = {
            str(player["position"]): player["name"]
            for player in players
            if isinstance(player, dict)
            and "position" in player
            and "name" in player
        }

        data = {
            "game_type": context.game_type,

            "session_id": session_id,

            "seat": seat,

            "role": role,

            "platform_phase": state.phase,

            "engine_phase": engine_phase,

            "day": day,

            "decision_type": decision_type,

            "decision_number": (
                self._debug_decision_number
            ),

            "state_version": version,

            "seat_mapping": seat_mapping,

            "observation_text": observation,

            "raw_state": raw,

            "legal_actions": legal_actions,
        }

        filename = (
            f"{self._debug_decision_number:03d}"
            f"_day_{day}"
            f"_{role}"
            f"_{decision_type}"
            f"_{engine_phase or state.phase}.json"
        )

        path = directory / filename

        # Avoid overwriting existing observations
        # if an agent process has been restarted.
        suffix = 1

        while path.exists():

            path = directory / (
                f"{Path(filename).stem}"
                f"_retry_{suffix}.json"
            )

            suffix += 1

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        print(
            "[werewolf-debug] "
            f"Seat={seat} "
            f"Role={role} "
            f"Day={day} "
            f"Phase={engine_phase} "
            f"Decision={decision_type}",
            flush=True,
        )

        print(
            f"[werewolf-debug] Saved {path}",
            flush=True,
        )

    def choose_action(
        self,
        state,
        context,
    ):

        self.save_observation(
            state,
            context,
            "action",
        )

        return super().choose_action(
            state,
            context,
        )

    def choose_message(
        self,
        state,
        context,
    ):

        self.save_observation(
            state,
            context,
            "message",
        )

        return super().choose_message(
            state,
            context,
        )


# ============================================================
# AGENT ENTRY POINT
# ============================================================

def create_agent():

    load_dotenv()

    strategy = STRATEGY_FILE.read_text(
        encoding="utf-8"
    )

    provider = StrategyProvider(
        provider_from_env(),
        strategy,
    )

    return WerewolfDebugAgent(
        provider
    )
