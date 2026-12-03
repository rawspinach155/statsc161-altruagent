"""Pokemon V9: candidate-based LLM tactical selection.

Uses corrected battle identities and existing
uncertainty-aware numerical analysis.

The model retains final strategic decision-making.
"""

from __future__ import annotations

from dotenv import load_dotenv

from examples.pokemon_v81_agent import (
    PokemonV81Agent,
)

from examples.llm.providers import (
    provider_from_env,
)


class PokemonV9Agent(PokemonV81Agent):

    def __init__(self, provider, **kwargs):

        super().__init__(
            provider,
            **kwargs,
        )

        self._candidate_selection_enabled = True


def create_agent():

    load_dotenv()

    return PokemonV9Agent(
        provider_from_env()
    )
