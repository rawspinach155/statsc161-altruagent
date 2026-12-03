"""Pokemon V8.1: adaptive protection-aware tactical agent.

Extends uncertainty-aware V8 search with observed
opponent behavior, adaptive response weighting,
defensive response diversity, and tactical guidance.

The LLM retains final strategic action selection.
"""

from __future__ import annotations

import json

from dotenv import load_dotenv

from examples.pokemon_v8_agent import (
    PokemonV8Agent,
)

from examples.llm.providers import (
    provider_from_env,
)

from examples.llm.pokemon_protection_guidance import (
    PROTECTION_STRATEGY,
    build_protection_guidance,
)


class PokemonV81Agent(PokemonV8Agent):

    def _additional_battle_analysis(
        self,
        state,
        context,
        observation,
        memory,
    ):

        result = super()._additional_battle_analysis(
            state,
            context,
            observation,
            memory,
        )

        if not isinstance(result, dict):
            return result

        try:

            guidance = build_protection_guidance(
                observation
            )

            result["protection_guidance"] = guidance

            strategy = result.get(
                "tactical_strategy", []
            )

            result["tactical_strategy"] = list(
                dict.fromkeys(
                    list(strategy)
                    + PROTECTION_STRATEGY
                )
            )

            tactical = result.get(
                "tactical_search", {}
            )

            standard = tactical.get(
                "behavior_weighting", {}
            )

            uncertain = tactical.get(
                "behavior_weighting_by_scenario", []
            )

            weighting_active = (
                standard.get("active", False)
                or any(
                    entry.get("active", False)
                    for entry in uncertain
                )
            )

            profiles = guidance[
                "opponents_with_revealed_protection"
            ]

            self._log(
                "[v81] "
                f"Turn={observation.get('turn')} "
                f"BehaviorWeighting={weighting_active} "
                f"ProtectionProfiles={len(profiles)}"
            )

            for profile in profiles:

                self._log(
                    "[v81] Protection profile: "
                    + json.dumps(profile)
                )

        except Exception as error:

            self._log(
                "[v81] Guidance error: "
                f"{type(error).__name__}: {error}"
            )

        return result


def create_agent():

    load_dotenv()

    return PokemonV81Agent(
        provider_from_env()
    )
