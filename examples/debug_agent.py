
"""Debugging agent for inspecting Pokemon game observations.

Captures:
- Every draft decision
- Team preview
- Every battle turn
- Forced-switch decisions
- Separate observations for each match and seat

Uses the analytical agent for gameplay.
Does not make additional LLM API calls.
"""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from examples.analytical_agent import AnalyticalAgent
from examples.llm.providers import provider_from_env


DEBUG_DIR = Path("debug_observations")


class DebugAgent(AnalyticalAgent):

    def __init__(self, provider):

        super().__init__(provider)

        self.saved_decisions = set()
        self.decision_number = 0

    def choose_action(self, state, context):

        if (context.game_type or "").startswith("pokemon"):

            try:

                self.save_observation(state, context)

            except (OSError, ValueError, TypeError) as exc:

                print(
                    f"[debug] Could not save observation: {exc}",
                    flush=True,
                )

        # Continue using the analytical agent normally.
        return super().choose_action(state, context)

    def save_observation(self, state, context):

        observation = state.raw.get("observation") or {}

        phase = state.phase
        seat = context.seat_position
        state_version = state.state_version

        session_id = str(
            state.raw.get("session_id") or "unknown_session"
        )

        # Sanitize the session ID before using it as a path.
        session_id = "".join(
            c for c in session_id
            if c.isalnum() or c in "-_"
        ) or "unknown_session"

        turn = observation.get("turn", 0)

        force_switch = observation.get("force_switch") or []

        is_forced_switch = any(force_switch)

        # Identify each distinct decision.
        decision_key = (
            session_id,
            phase,
            state_version,
            turn,
            is_forced_switch,
        )

        if decision_key in self.saved_decisions:
            return

        self.decision_number += 1

        # Separate folders for each match and player.
        match_dir = DEBUG_DIR / session_id
        seat_dir = match_dir / f"seat_{seat}"

        seat_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Generate descriptive filenames.
        if phase == "draft":

            pick = observation.get("pick_number", 0)

            filename = (
                f"{self.decision_number:03d}_"
                f"draft_pick_{pick}.json"
            )

        elif phase == "team_preview":

            filename = (
                f"{self.decision_number:03d}_"
                "team_preview.json"
            )

        elif phase == "moving":

            decision_type = (
                "forced_switch"
                if is_forced_switch
                else "battle"
            )

            filename = (
                f"{self.decision_number:03d}_"
                f"turn_{turn:03d}_"
                f"{decision_type}.json"
            )

        else:

            filename = (
                f"{self.decision_number:03d}_"
                f"{phase}.json"
            )

        filepath = seat_dir / filename

        # Save the complete observation and legal actions.
        data = {
            "game_type": context.game_type,
            "seat": seat,
            "phase": phase,
            "turn": turn,
            "state_version": state_version,
            "decision_number": self.decision_number,
            "is_forced_switch": is_forced_switch,
            "raw_state": state.raw,
            "legal_actions": [
                {
                    "action_id": action.action_id,
                    "label": action.label,
                    "input": action.input,
                }
                for action in state.legal_actions
            ],
        }

        filepath.write_text(
            json.dumps(
                data,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

        self.saved_decisions.add(decision_key)

        print(
            f"[debug] Saved observation: {filepath}",
            flush=True,
        )


def create_agent():

    load_dotenv()

    return DebugAgent(
        provider_from_env()
    )
