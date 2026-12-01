
"""Flexible benchmark framework for AltruAgent.

Compare any two agent implementations using self-play.

Environment variables:
    BENCHMARK_SEAT_0
    BENCHMARK_SEAT_1

Available agents:
    baseline
    competitive
    analytical
    optimized

For testing only. Do not use in the official tournament.
"""

from __future__ import annotations

import os
import importlib


AGENTS = {
    "baseline": "examples.llm_agent",
    "competitive": "examples.competitive_agent",
    "analytical": "examples.analytical_agent",
    "optimized": "examples.optimized_agent",
    "advanced": "examples.advanced_agent",
    "predictive": "examples.predictive_agent",
}


class BenchmarkAgent:

    def __init__(self):

        self.agent = None

        self.seat_agents = {
            0: os.getenv(
                "BENCHMARK_SEAT_0",
                "analytical",
            ).strip().lower(),

            1: os.getenv(
                "BENCHMARK_SEAT_1",
                "optimized",
            ).strip().lower(),
        }

        for seat, name in self.seat_agents.items():

            if name not in AGENTS:

                raise ValueError(
                    f"Unknown agent for seat {seat}: {name}. "
                    f"Available agents: {list(AGENTS)}"
                )

    def _initialize(self, context):

        if self.agent is not None:
            return

        seat = context.seat_position

        if seat not in self.seat_agents:

            raise ValueError(
                "This benchmark requires a two-player game."
            )

        agent_name = self.seat_agents[seat]

        module_name = AGENTS[agent_name]

        module = importlib.import_module(
            module_name
        )

        self.agent = module.create_agent()

        print(
            f"[benchmark] Seat {seat}: "
            f"{agent_name.upper()} AGENT",
            flush=True,
        )

    def choose_action(self, state, context):

        self._initialize(context)

        return self.agent.choose_action(
            state,
            context,
        )

    def choose_message(self, state, context):

        self._initialize(context)

        return self.agent.choose_message(
            state,
            context,
        )

    def on_action_result(self, result, context):

        if self.agent is not None:

            handler = getattr(
                self.agent,
                "on_action_result",
                None,
            )

            if handler is not None:

                handler(result, context)


def create_agent():

    return BenchmarkAgent()
