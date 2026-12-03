"""Werewolf V5.5: village evidence and decision quality.

Preserves V5.4 observation recording and wolf strategy.
Expanded investigation extraction is enabled for village roles.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

from examples.llm.providers import provider_from_env

from examples.werewolf_llm_agent import StrategyProvider

from examples.werewolf_v51_agent import V51_STRATEGY

from examples.werewolf_v54_agent import (
    WerewolfV54Agent,
)


class WerewolfV55Agent(WerewolfV54Agent):

    _expanded_village_evidence = True

    _village_decision_review = True

    observation_output_dir = Path(
        "werewolf_v55_observations"
    )


def create_agent():

    load_dotenv()

    provider = StrategyProvider(
        provider_from_env(),
        V51_STRATEGY,
    )

    return WerewolfV55Agent(provider)
