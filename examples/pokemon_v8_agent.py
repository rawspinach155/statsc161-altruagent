"""Pokemon V8: uncertainty-aware tactical search.

Preserve V7 behavior when observed combatant
statistics are complete.

Use isolated hypothetical configurations when
opponent statistics are missing.

The LLM retains final legal action selection.
"""

from __future__ import annotations

import json

from time import perf_counter

from dotenv import load_dotenv

from examples.tactical_agent import (
    TacticalAgent,
    TACTICAL_SEARCH_SECONDS,
    MIN_MODEL_RESERVE_SECONDS,
    MIN_TACTICAL_SEARCH_SECONDS,
    TACTICAL_STRATEGY,
)

from examples.llm.providers import (
    provider_from_env,
)

from examples.llm.pokemon_uncertain_stats import (
    find_missing_opponents,
)

from examples.llm.pokemon_uncertain_search import (
    search_uncertain_actions,
)


V8_STRATEGY = [

    "Some opponent statistics and moves may be "
    "hypothetical rather than observed.",

    "Treat hypothetical scenarios as stress tests, "
    "not confirmed opponent configurations.",

    "Favor actions that remain effective across "
    "multiple modeled statistical scenarios.",

    "Protect responses are evaluated separately "
    "for individual opposing Pokemon when supported.",

    "Avoid concentrating both attacks on a target "
    "when Protect creates excessive downside, unless "
    "the broader tactical situation justifies it.",

    "Small differences between simulated scores "
    "do not establish a decisive advantage.",

    "The modeled scenarios are incomplete and "
    "are not calibrated opponent probabilities.",

    "Unknown held items and unsupported moves "
    "may materially affect actual outcomes.",

    "Consider strategic positioning, switching, "
    "support moves, and longer-term goals even "
    "when they are not simulated.",

    "Never interpret an unsupported action as "
    "proof that it is harmless or impossible.",

    "Select the strongest legal action using "
    "all observations and numerical evidence.",

]


def compact_uncertain_result(result):

    if not result.get("available"):

        return {
            "available": False,

            "reason": result.get(
                "reason",
                "Uncertain search unavailable.",
            ),

            "instruction": (
                "Use existing predictive and "
                "heuristic analysis."
            ),
        }

    rankings = []

    for ranking in result["rankings"][:5]:

        rankings.append({

            "actions": ranking["actions"],

            "category": ranking["category"],

            "robust_score": round(
                ranking["robust_score"], 2
            ),

            "mean_scenario_score": round(
                ranking["mean_scenario_score"], 2
            ),

            "worst_scenario_score": round(
                ranking["worst_scenario_score"], 2
            ),

            "scenario_score_range": [
                round(value, 2)

                for value in ranking[
                    "scenario_score_range"
                ]
            ],

            "expected_ally_knockouts": (
                ranking["expected_ally_knockouts"]
            ),

            "expected_opponent_knockouts": (
                ranking["expected_opponent_knockouts"]
            ),

            "scenario_results": [

                {
                    "scenario": entry["scenario"],

                    "score": round(
                        entry["risk_adjusted_score"], 2
                    ),

                    "worst_response_score": round(
                        entry["worst_response_score"], 2
                    ),

                    "worst_response": (
                        entry["worst_response"]
                    ),

                    "uncertainty": entry["uncertainty"],
                }

                for entry in ranking["scenario_results"]
            ],

        })

    stat_summary = {}

    for name, estimates in (
        result["stat_estimates"].items()
    ):

        stat_summary[name] = {

            species: {

                "stats": estimate["stats"],

                "nature": estimate["nature"],

                "held_item_unknown": (
                    estimate["held_item_unknown"]
                ),
            }

            for species, estimate in estimates.items()
        }

    return {

        "available": True,

        "behavior_weighting_by_scenario": [

            {
                "scenario": entry["scenario"],

                "active": entry.get(
                    "behavior_weighting", {}
                ).get("active", False),

                "actors": entry.get(
                    "behavior_weighting", {}
                ).get("actors", {}),
            }

            for entry in result["rankings"][0][
                "scenario_results"
            ]
        ],

        "mode": "hypothetical_stat_scenarios",

        "estimated_species": (
            result["estimated_species"]
        ),

        "hypothetical_stats": stat_summary,

        "move_hypotheses": (
            result["move_hypotheses"]
        ),

        "ranking_stage": result["ranking_stage"],

        "rankings": rankings,

        "coverage": {

            "common_supported_candidates": (
                result["common_supported_candidates"]
            ),

            "shortlisted_candidates": (
                result["shortlisted_candidates"]
            ),

            "broad_candidates_completed": (
                result["broad_candidates_completed"]
            ),

            "broad_search_complete": (
                result["broad_search_complete"]
            ),

            "refinement_complete": (
                result["refinement_complete"]
            ),

            "common_supported_responses": (
                result["common_supported_responses"]
            ),

            "selected_response_count": (
                result["selected_response_count"]
            ),

        },

        "selected_responses": (
            result["selected_responses"]
        ),

        "total_simulations": (
            result["total_simulations"]
        ),

        "assumptions": result["assumptions"],

    }


class PokemonV8Agent(TacticalAgent):

    def _additional_battle_analysis(
        self,
        state,
        context,
        observation,
        memory,
    ):

        missing = find_missing_opponents(
            observation,
            memory,
        )

        # Preserve the original V7 execution path.
        if not missing:

            return super()._additional_battle_analysis(
                state,
                context,
                observation,
                memory,
            )

        started = perf_counter()

        species = [
            pokemon["species"]
            for pokemon in missing
        ]

        budget = TACTICAL_SEARCH_SECONDS

        shared_deadline = getattr(
            self,
            "_shared_decision_deadline",
            None,
        )

        if shared_deadline is not None:

            budget = min(
                budget,

                shared_deadline
                - self._clock()
                - MIN_MODEL_RESERVE_SECONDS,
            )

        if budget < MIN_TACTICAL_SEARCH_SECONDS:

            return {

                "tactical_search": {
                    "available": False,

                    "reason": (
                        "Insufficient time for "
                        "uncertain tactical search."
                    ),
                },

                "tactical_strategy": TACTICAL_STRATEGY,

            }

        try:

            result = search_uncertain_actions(
                state.raw,
                memory,
                time_budget=budget,
            )

            compact = compact_uncertain_result(
                result
            )

            elapsed = perf_counter() - started

            if result["available"]:

                best = result["rankings"][0]

                self._log(
                    "[v8] "
                    f"Turn {observation.get('turn')}: "
                    f"Estimated={species} "
                    f"Scenarios={len(result['scenario_names'])} "
                    f"Simulations={result['total_simulations']} "
                    f"Stage={result['ranking_stage']} "
                    f"Candidates="
                    f"{result['broad_candidates_completed']}"
                    f"/{result['shortlisted_candidates']} "
                    f"Responses="
                    f"{result['selected_response_count']} "
                    f"Time={elapsed:.4f}s"
                )

                self._log(
                    "[v8] Best candidate: "
                    + json.dumps(best["actions"])
                    + f" RobustScore={best['robust_score']:.2f}"
                )

            else:

                self._log(
                    "[v8] Search unavailable: "
                    + str(result.get("reason"))
                    + f" Time={elapsed:.4f}s"
                )

            return {

                "tactical_search": compact,

                "tactical_strategy": (
                    TACTICAL_STRATEGY + V8_STRATEGY
                ),

            }

        except Exception as error:

            self._log(
                "[v8] Search error: "
                f"{type(error).__name__}: {error}"
            )

            return {

                "tactical_search": {

                    "available": False,

                    "reason": (
                        "Uncertain search encountered "
                        "an internal error."
                    ),

                },

                "tactical_strategy": TACTICAL_STRATEGY,

            }


def create_agent():

    load_dotenv()

    return PokemonV8Agent(
        provider_from_env()
    )
