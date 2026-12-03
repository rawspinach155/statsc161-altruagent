"""V7 Pokemon tournament agent with tactical simulation.

Monte Carlo search supplies numerical evidence.
The LLM retains responsibility for strategic decisions.
"""

from __future__ import annotations

import json

from time import perf_counter

from dotenv import load_dotenv

from examples.competitive_agent import (
    _time_budget,
)

from examples.predictive_agent import (
    PredictiveAgent,
)

from examples.llm.providers import (
    provider_from_env,
)

from examples.llm.pokemon_tactical_search import (
    search_tactical_actions,
)


TACTICAL_SEARCH_SECONDS = 3.0

MIN_MODEL_RESERVE_SECONDS = 8.0

MIN_TACTICAL_SEARCH_SECONDS = 0.05

MAX_PROMPT_RANKINGS = 5

MAX_UNSUPPORTED_ACTIONS = 12

MAX_UNSUPPORTED_RESPONSES = 4


TACTICAL_STRATEGY = [
    (
        "Use tactical simulation as numerical evidence "
        "for your final strategic decision."
    ),

    (
        "Risk-adjusted scores describe one-turn outcomes, "
        "not match win probabilities."
    ),

    (
        "Opponent responses use blended uniform and "
        "observed-behavior heuristic weights when "
        "sufficient evidence exists. These weights "
        "are not calibrated opponent probabilities."
    ),

    (
        "Favor reliable knockouts, efficient damage trades, "
        "and preservation of important allied Pokemon."
    ),

    (
        "Avoid redundant focus fire when one attack "
        "already reliably knocks out the target, unless "
        "concentration is justified by the tactical context."
    ),

    (
        "Consider Protect, speed control, priority attacks, "
        "retargeting, healing, recoil, and potential "
        "opponent disruption."
    ),

    (
        "Under Trick Room, reducing opposing Speed "
        "can benefit the opponent. Consider remaining "
        "field duration and actual move order."
    ),

    (
        "Immediate HP advantage is not the only objective. "
        "Consider switching, future positioning, "
        "setup opportunities, and remaining team members."
    ),

    (
        "Switching and redirection are not fully simulated. "
        "You may select any legal action, including "
        "actions excluded from tactical search."
    ),

    (
        "Do not assume unsupported opponent responses "
        "are impossible."
    ),

    (
        "If the broad search is incomplete, untested "
        "strategies may be stronger than the listed results."
    ),

    (
        "Compare scores within the same simulation stage. "
        "Broad and refined scores have different "
        "sampling uncertainty."
    ),

    (
        "Small differences between tactical scores "
        "are not decisive evidence of superiority."
    ),

    (
        "Use original legal option indices and targets. "
        "Never invent actions, moves, or target indices."
    ),

    (
        "If tactical search is unavailable, continue "
        "using predictive analysis, battle observations, "
        "and independent strategic reasoning."
    ),
]


def compact_ranking(ranking):

    return {
        "actions": ranking["actions"],

        "category": ranking["category"],

        "risk_adjusted_score": round(
            ranking["risk_adjusted_score"], 2
        ),

        "average_score": round(
            ranking["average_score"], 2
        ),

        "worst_response_score": round(
            ranking["worst_response_score"], 2
        ),

        "worst_response": ranking[
            "worst_response"
        ],

        "expected_ally_knockouts": round(
            ranking["expected_ally_knockouts"], 3
        ),

        "expected_opponent_knockouts": round(
            ranking["expected_opponent_knockouts"], 3
        ),

        "probability_positive_score": round(
            ranking["probability_positive_score"], 3
        ),

        "probability_negative_score": round(
            ranking["probability_negative_score"], 3
        ),

        "mean_ally_hp_loss": round(
            ranking["mean_ally_hp_loss"], 3
        ),

        "mean_opponent_hp_loss": round(
            ranking["mean_opponent_hp_loss"], 3
        ),

        "responses_evaluated": ranking[
            "responses_evaluated"
        ],

        "simulations_per_response": ranking[
            "simulations_per_response"
        ],

        "uncertainty": ranking[
            "uncertainty_events_per_turn"
        ],
    }


def compact_tactical_result(result):

    if not result.get("available"):

        return {
            "available": False,

            "reason": result.get(
                "reason",
                "Tactical search unavailable.",
            ),

            "missing_combatants": result.get(
                "missing_combatants", []
            ),

            "instruction": (
                "Use the existing predictive and "
                "heuristic analysis instead."
            ),
        }

    rankings = [
        compact_ranking(ranking)

        for ranking in result["rankings"][
            :MAX_PROMPT_RANKINGS
        ]
    ]

    compact = {
        "available": True,

        "ranking_stage": result[
            "ranking_stage"
        ],

        "rankings": rankings,

        "coverage": {
            "legal_action_combinations": result[
                "total_legal_pairs"
            ],

            "supported_action_combinations": result[
                "total_supported_pairs"
            ],

            "shortlisted_action_combinations": result[
                "shortlisted_pairs"
            ],

            "broad_candidates_completed": result[
                "broad_candidates_completed"
            ],

            "refined_candidates_completed": result[
                "refined_candidates_completed"
            ],

            "broad_search_complete": result[
                "broad_search_complete"
            ],

            "refinement_complete": result[
                "refinement_complete"
            ],

            "opponent_responses_enumerated": result[
                "opponent_responses_enumerated"
            ],

            "opponent_responses_shortlisted": result[
                "opponent_responses_shortlisted"
            ],

            "opponent_responses_supported": result[
                "opponent_responses_supported"
            ],

            "shortlisted_response_coverage": result[
                "opponent_response_coverage"
            ],
        },

        "unsupported_allied_actions": result[
            "unsupported_allied_actions"
        ][:MAX_UNSUPPORTED_ACTIONS],

        "unsupported_opponent_responses": result[
            "unsupported_responses"
        ][:MAX_UNSUPPORTED_RESPONSES],

        "total_simulations": result[
            "total_simulations"
        ],

        "assumptions": result[
            "assumptions"
        ],
    }

    # Response weights are shared by candidates
    # evaluated against the same response set.

    behavior = result["rankings"][0].get(
        "behavior_weighting", {}
    )

    if behavior:

        compact["behavior_weighting"] = {

            "active": behavior.get(
                "active", False
            ),

            "actors": behavior.get(
                "actors", {}
            ),
        }

    if result["ranking_stage"] == "refined":

        refined_signatures = {
            ranking["signature"]

            for ranking in result[
                "refined_rankings"
            ]
        }

        alternatives = [
            compact_ranking(ranking)

            for ranking in result[
                "broad_rankings"
            ]

            if ranking["signature"]
            not in refined_signatures
        ][:2]

        if alternatives:

            compact[
                "additional_broad_alternatives"
            ] = alternatives

    elif result["refined_rankings"]:

        compact[
            "partial_refinement_results"
        ] = [
            compact_ranking(ranking)

            for ranking in result[
                "refined_rankings"
            ][:MAX_PROMPT_RANKINGS]
        ]

    if not result["broad_search_complete"]:

        compact["coverage_warning"] = (
            "Some shortlisted candidates were not "
            "evaluated. Rankings are incomplete."
        )

    return compact


class TacticalAgent(PredictiveAgent):

    def choose_action(
        self,
        state,
        context,
    ):

        budget = _time_budget(
            state,
            context,
        )

        started = self._clock()

        self._shared_decision_deadline = (
            None
            if budget is None
            else started + budget
        )

        try:

            return super().choose_action(
                state,
                context,
            )

        finally:

            elapsed = self._clock() - started

            self._shared_decision_deadline = None

            self._log(
                "[tactical] Total decision time="
                f"{elapsed:.4f}s"
            )


    def _additional_battle_analysis(
        self,
        state,
        context,
        observation,
        memory,
    ):

        started = perf_counter()

        search_budget = TACTICAL_SEARCH_SECONDS

        shared_deadline = getattr(
            self,
            "_shared_decision_deadline",
            None,
        )

        if shared_deadline is not None:

            remaining = (
                shared_deadline
                - self._clock()
            )

            search_budget = min(
                TACTICAL_SEARCH_SECONDS,
                remaining - MIN_MODEL_RESERVE_SECONDS,
            )

        if search_budget < MIN_TACTICAL_SEARCH_SECONDS:

            self._log(
                "[tactical] Search skipped: "
                "Preserving time for model reasoning."
            )

            return {
                "tactical_search": {
                    "available": False,
                    "reason": (
                        "Insufficient remaining decision "
                        "time for tactical search."
                    ),
                },
                "tactical_strategy": TACTICAL_STRATEGY,
            }

        try:

            result = search_tactical_actions(
                state.raw,
                memory,
                time_budget=search_budget,
            )

            compact = compact_tactical_result(
                result
            )

            elapsed = perf_counter() - started

            if result.get("available"):

                best = result["rankings"][0]

                self._log(
                    "[tactical] "
                    f"Turn {observation.get('turn')}: "
                    f"{result['total_simulations']} simulations, "
                    f"stage={result['ranking_stage']}, "
                    f"broad={result['broad_candidates_completed']}"
                    f"/{result['shortlisted_pairs']}, "
                    f"responses={result['opponent_responses_supported']}"
                    f"/{result['opponent_responses_shortlisted']}, "
                    f"time={elapsed:.4f}s"
                )

                self._log(
                    "[tactical] Best candidate: "
                    + json.dumps(best["actions"])
                    + f" score={best['risk_adjusted_score']:.2f}"
                )

                self._log(
                    "[tactical] Cache: "
                    + json.dumps(result["cache"])
                )

            else:

                self._log(
                    "[tactical] Search unavailable: "
                    + str(result.get("reason"))
                    + f" time={elapsed:.4f}s"
                )

            return {
                "tactical_search": compact,

                "tactical_strategy": TACTICAL_STRATEGY,
            }

        except Exception as error:

            self._log(
                "[tactical] Search error: "
                f"{type(error).__name__}: {error}"
            )

            return {
                "tactical_search": {
                    "available": False,

                    "reason": (
                        "Tactical search encountered "
                        "an internal error."
                    ),

                    "instruction": (
                        "Continue using predictive "
                        "and heuristic analysis."
                    ),
                },

                "tactical_strategy": TACTICAL_STRATEGY,
            }


def create_agent():

    load_dotenv()

    return TacticalAgent(
        provider_from_env()
    )
