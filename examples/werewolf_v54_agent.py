"""Werewolf V5.4: expanded role-count support and observability.

Preserves V5.1/V5.3 strategic decisions.
Records only the current agent's own observations.
Recorded data is never used as gameplay input.
"""

from __future__ import annotations

import json
import os
import time
import uuid

from pathlib import Path
from dataclasses import asdict, is_dataclass

from dotenv import load_dotenv

from examples.llm.providers import provider_from_env

from examples.werewolf_llm_agent import StrategyProvider

from examples.werewolf_v51_agent import (
    WerewolfV51Agent,
    V51_STRATEGY,
)

from examples.werewolf_debug_agent import extract_role


OUTPUT_DIR = Path("werewolf_v54_observations")


def serialize(value):

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if is_dataclass(value):
        return asdict(value)

    if isinstance(value, dict):
        return {
            str(k): serialize(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [serialize(v) for v in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


class WerewolfV54Agent(WerewolfV51Agent):

    observation_output_dir = None

    def __init__(self, provider):

        super().__init__(provider)

        self._record_number = 0

        self._record_context = None

    def _identify(self, state, context):

        raw = state.raw

        game_state = raw.get("game_state") or {}

        if not isinstance(game_state, dict):
            game_state = {}

        return {
            "session_id": str(
                raw.get("session_id")
                or context.session_id
            ),
            "seat": context.seat_position,
            "role": extract_role(
                raw.get("observation", "")
            ),
            "day": game_state.get("day"),
            "engine_phase": game_state.get("phase"),
            "platform_phase": state.phase,
        }

    def _safe_record(
        self,
        state,
        context,
        decision_type,
    ):

        if context.game_type != "werewolf":
            return None

        try:

            identity = self._identify(
                state,
                context,
            )

            self._record_context = identity

            self._record_number += 1

            directory = (
                (self.observation_output_dir or OUTPUT_DIR)
                / identity["session_id"]
                / f"seat_{identity['seat']}"
            )

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            filename = (
                f"{self._record_number:04d}"
                f"_day_{identity['day']}"
                f"_{identity['role']}"
                f"_{decision_type}"
                f"_{os.getpid()}"
                f"_{uuid.uuid4().hex[:8]}.json"
            )

            path = directory / filename

            data = {
                **identity,
                "decision_type": decision_type,
                "decision_number": self._record_number,
                "recorded_at": time.time(),
                "pid": os.getpid(),
                "state_version": getattr(
                    state,
                    "state_version",
                    state.raw.get("state_version"),
                ),
                "raw_state": state.raw,
                "legal_actions": [
                    {
                        "action_id": getattr(
                            action, "action_id", None
                        ),
                        "label": getattr(
                            action, "label", None
                        ),
                        "input": getattr(
                            action, "input", None
                        ),
                    }
                    for action in (
                        state.legal_actions or []
                    )
                ],
            }

            with path.open(
                "x",
                encoding="utf-8",
            ) as f:

                json.dump(
                    data,
                    f,
                    ensure_ascii=False,
                    default=str,
                    indent=2,
                )

            print(
                "[v54-observation] "
                f"Session={identity['session_id']} "
                f"Seat={identity['seat']} "
                f"Role={identity['role']} "
                f"Day={identity['day']} "
                f"Phase={identity['engine_phase']} "
                f"Decision={decision_type} "
                f"Record={self._record_number}",
                flush=True,
            )

            return path

        except Exception as exc:

            print(
                f"[v54-recording-error] {exc}",
                flush=True,
            )

            return None

    def _record_result(
        self,
        path,
        result,
        elapsed,
    ):

        if path is None:
            return

        try:

            result_path = path.with_suffix(
                ".decision.json"
            )

            payload = {
                "observation_file": path.name,
                "decision": serialize(result),
                "reasoning_summary": getattr(
                    result,
                    "reasoning_summary",
                    None,
                ),
                "action": serialize(
                    getattr(
                        result,
                        "action",
                        result,
                    )
                ),
                "elapsed_seconds": round(
                    elapsed, 6
                ),
            }

            with result_path.open(
                "x",
                encoding="utf-8",
            ) as f:

                json.dump(
                    payload,
                    f,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )

            print(
                "[v54-decision] "
                f"Session={self._record_context['session_id']} "
                f"Seat={self._record_context['seat']} "
                f"Role={self._record_context['role']} "
                f"Record={self._record_number} "
                f"Time={elapsed:.4f}s "
                f"Decision={json.dumps(serialize(result), default=str)}",
                flush=True,
            )

        except Exception as exc:

            print(
                f"[v54-recording-error] {exc}",
                flush=True,
            )

    def choose_action(self, state, context):

        path = self._safe_record(
            state,
            context,
            "action",
        )

        start = time.monotonic()

        result = super().choose_action(
            state,
            context,
        )

        self._record_result(
            path,
            result,
            time.monotonic() - start,
        )

        return result

    def choose_message(self, state, context):

        path = self._safe_record(
            state,
            context,
            "message",
        )

        start = time.monotonic()

        result = super().choose_message(
            state,
            context,
        )

        self._record_result(
            path,
            result,
            time.monotonic() - start,
        )

        return result


def create_agent():

    load_dotenv()

    provider = StrategyProvider(
        provider_from_env(),
        V51_STRATEGY,
    )

    return WerewolfV54Agent(provider)
