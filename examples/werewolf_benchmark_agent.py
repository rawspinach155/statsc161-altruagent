
"""Standardized benchmark wrapper for Werewolf agents.

Selects one of four implementations using an environment
variable and records consistent local diagnostic logs.

Does not modify the underlying agent's gameplay decisions.
"""

from __future__ import annotations

import importlib
import os

from examples.llm.werewolf_inference import (
    parse_game_state,
)


# ============================================================
# AVAILABLE AGENTS
# ============================================================

AGENTS = {
    "baseline": "examples.werewolf_llm_agent",

    "strategic": "examples.werewolf_strategic_agent",

    "advanced": "examples.werewolf_advanced_agent",

    "optimized": "examples.werewolf_optimized_agent",

    "v51": "examples.werewolf_v51_agent",
}


# ============================================================
# BENCHMARK WRAPPER
# ============================================================

class WerewolfBenchmarkAgent:

    def __init__(self, version):

        if version not in AGENTS:

            raise ValueError(
                f"Unknown benchmark agent: {version}"
            )

        self.version = version

        module = importlib.import_module(
            AGENTS[version]
        )

        self.agent = module.create_agent()

        self.logged_session = None

        self.logged_role = False

        self.action_count = 0

        self.public_message_count = 0

        self.private_message_count = 0

        print(
            "[werewolf-benchmark] "
            f"Version={version}",
            flush=True,
        )

    # --------------------------------------------------------
    # STANDARDIZED STATE LOGGING
    # --------------------------------------------------------

    def _observe(self, state, context):

        parsed = parse_game_state(
            state.raw
        )

        session = parsed["session_id"]

        if session != self.logged_session:

            self.logged_session = session

            self.logged_role = False

            self.action_count = 0

            self.public_message_count = 0

            self.private_message_count = 0

        role = parsed["own_role"]

        if (
            not self.logged_role
            and role != "unknown"
        ):

            print(
                "[werewolf-benchmark] "
                f"Role={role} "
                f"Seat={context.seat_position} "
                f"Players={len(parsed['all_seats'])}",
                flush=True,
            )

            self.logged_role = True

        return parsed

    # --------------------------------------------------------
    # GAME ACTIONS
    # --------------------------------------------------------

    def choose_action(self, state, context):

        parsed = self._observe(
            state,
            context,
        )

        result = self.agent.choose_action(
            state,
            context,
        )

        self.action_count += 1

        # Support both direct legal actions and
        # actions wrapped with reasoning metadata.
        action = getattr(
            result,
            "action",
            result,
        )

        action_id = getattr(
            action,
            "action_id",
            None,
        )

        label = getattr(
            action,
            "label",
            None,
        )

        print(
            "[werewolf-benchmark] "
            f"Decision={self.action_count} "
            f"Day={parsed['day']} "
            f"Phase={parsed['phase']} "
            f"ActionID={action_id} "
            f"Action={label}",
            flush=True,
        )

        return result

    # --------------------------------------------------------
    # MESSAGING
    # --------------------------------------------------------

    def choose_message(self, state, context):

        parsed = self._observe(
            state,
            context,
        )

        result = self.agent.choose_message(
            state,
            context,
        )

        content = getattr(
            result,
            "content",
            None,
        )

        if content:

            recipients = getattr(
                result,
                "recipients",
                [],
            ) or []

            if recipients:

                self.private_message_count += 1

                visibility = "private"

            else:

                self.public_message_count += 1

                visibility = "public"

            print(
                "[werewolf-benchmark] "
                f"Message={visibility} "
                f"Day={parsed['day']} "
                f"PublicTotal="
                f"{self.public_message_count} "
                f"PrivateTotal="
                f"{self.private_message_count}",
                flush=True,
            )

        return result

    # --------------------------------------------------------
    # DELEGATE REMAINING CALLBACKS
    # --------------------------------------------------------

    def on_action_result(self, *args, **kwargs):

        callback = getattr(
            self.agent,
            "on_action_result",
            None,
        )

        if callback is not None:

            return callback(
                *args,
                **kwargs,
            )

        return None

    def __getattr__(self, name):

        return getattr(
            self.agent,
            name,
        )


# ============================================================
# ENTRY POINT
# ============================================================

def create_agent():

    version = os.environ.get(
        "WEREWOLF_BENCHMARK_AGENT",
        "baseline",
    ).strip().lower()

    return WerewolfBenchmarkAgent(
        version
    )
