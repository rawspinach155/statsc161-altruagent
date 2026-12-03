"""Shared-budget tactical search under incomplete information.

Hypothetical configurations are isolated from observed
draft memory. Only candidates evaluated across all
scenarios receive aggregate rankings.
"""

from __future__ import annotations

from statistics import mean
from time import perf_counter

from examples.llm.pokemon_uncertain_stats import (
    build_scenario_memories,
)

from examples.llm.pokemon_uncertain_moves import (
    attach_move_hypotheses,
)

from examples.llm.pokemon_simulation_adapter import (
    adapt_battle,
    convert_opponent_pairs,
)

from examples.llm.pokemon_opponent import (
    analyze_opponent_threats,
)

from examples.llm.pokemon_opponent_actions import (
    generate_opponent_pairs,
)

from examples.llm.pokemon_dynamic_damage import (
    DynamicDamageEstimator,
)

from examples.llm.pokemon_tactical_search import (
    generate_allied_pairs,
    evaluate_candidate,
    compact_response,
)


MAX_CANDIDATES = 12
MAX_RESPONSES = 8

BROAD_TRIALS = 4
REFINEMENT_TRIALS = 12
REFINEMENT_CANDIDATES = 3

WORST_SCENARIO_WEIGHT = 0.30


def unavailable(reason, **details):

    return {
        "available": False,
        "reason": reason,
        "rankings": [],
        **details,
    }


def response_signature(response):

    return tuple(sorted(
        (
            action["actor"],
            action.get("move") or "",
            tuple(sorted(
                (action.get("damage_by_target") or {}).keys()
            )),
            tuple(sorted(
                action.get("support_targets") or []
            )),
        )

        for action in response["actions"]
    ))


def prepare_scenario(raw_state, scenario):

    memory = scenario["memory"]

    state = adapt_battle(
        raw_state,
        memory,
    )

    if not state["complete"]:

        return unavailable(
            "Incomplete scenario combatants.",
            missing=state["missing_combatants"],
        )

    allied = generate_allied_pairs(
        state,
        max_pairs=256,
    )

    if not allied["pairs"]:

        return unavailable(
            "No supported allied candidates."
        )

    threats = analyze_opponent_threats(
        state["observation"],
        memory,
    )

    hypotheses = generate_opponent_pairs(
        threats,
        state["observation"],
    )

    converted = convert_opponent_pairs(
        hypotheses["pairs"],
        memory,
        state,
    )

    responses = [
        response

        for response in converted

        if response["supported"]
    ]

    if not responses:

        return unavailable(
            "No supported opponent responses."
        )

    return {
        "available": True,

        "name": scenario["name"],

        "state": state,

        "candidates": {
            pair["signature"]: pair
            for pair in allied["pairs"]
        },

        "responses": {
            response_signature(response): response
            for response in responses
        },

        "estimator": DynamicDamageEstimator(
            state["observation"],
            memory,
        ),
    }


def select_common_candidates(prepared):

    common = set(
        prepared[0]["candidates"]
    )

    for scenario in prepared[1:]:

        common.intersection_update(
            scenario["candidates"]
        )

    candidates = []

    for signature in common:

        versions = [
            scenario["candidates"][signature]
            for scenario in prepared
        ]

        candidates.append({
            "signature": signature,

            "category": versions[0]["category"],

            "heuristic_score": mean(
                candidate["heuristic_score"]
                for candidate in versions
            ),
        })

    candidates.sort(
        key=lambda item: (
            -item["heuristic_score"],
            repr(item["signature"]),
        ),
    )

    selected = []
    selected_signatures = set()
    categories = set()

    # Preserve strategic diversity.
    for candidate in candidates:

        if len(selected) >= MAX_CANDIDATES:
            break

        category = candidate["category"]

        if category in categories:
            continue

        selected.append(candidate)

        selected_signatures.add(
            candidate["signature"]
        )

        categories.add(category)

    for candidate in candidates:

        if len(selected) >= MAX_CANDIDATES:
            break

        if candidate["signature"] in selected_signatures:
            continue

        selected.append(candidate)

        selected_signatures.add(
            candidate["signature"]
        )

    return selected, len(common)


def select_common_responses(prepared):

    common = set(
        prepared[0]["responses"]
    )

    for scenario in prepared[1:]:

        common.intersection_update(
            scenario["responses"]
        )

    ranked = sorted(
        common,

        key=lambda signature: (
            -mean(
                scenario["responses"][signature].get(
                    "heuristic_score", 0
                )
                for scenario in prepared
            ),
            repr(signature),
        ),
    )

    selected = []

    actors = sorted({
        action[0]

        for signature in ranked

        for action in signature
    })

    def include_best(predicate):

        if len(selected) >= MAX_RESPONSES:
            return

        # Existing selections can satisfy
        # more than one coverage requirement.
        if any(
            predicate(signature)
            for signature in selected
        ):
            return

        for signature in ranked:

            if signature in selected:
                continue

            if predicate(signature):

                selected.append(signature)
                return

    # ----------------------------------------
    # INDIVIDUAL DEFENSIVE COVERAGE
    # ----------------------------------------

    for actor in actors:

        # Prefer a response where this opponent
        # protects while its partner attacks.
        include_best(
            lambda signature, actor=actor: (

                any(
                    action[0] == actor
                    and action[1] == "protect"

                    for action in signature
                )

                and (

                    len(signature) == 1

                    or any(
                        action[0] != actor
                        and bool(action[2])

                        for action in signature
                    )
                )
            )
        )

        # If no such mixed response exists,
        # preserve any available Protect response.
        include_best(
            lambda signature, actor=actor: any(
                action[0] == actor
                and action[1] == "protect"

                for action in signature
            )
        )

    # ----------------------------------------
    # INDIVIDUAL DISRUPTION COVERAGE
    # ----------------------------------------

    for actor in actors:

        include_best(
            lambda signature, actor=actor: any(
                action[0] == actor
                and action[1] == "fakeout"

                for action in signature
            )
        )

    # ----------------------------------------
    # JOINT DEFENSIVE COVERAGE
    # ----------------------------------------

    include_best(
        lambda signature: (
            len(signature) == 2
            and all(
                action[1] == "protect"
                for action in signature
            )
        )
    )

    # ----------------------------------------
    # OFFENSIVE RESPONSE DIVERSITY
    # ----------------------------------------

    for category in (
        "concentrated_attack",
        "distributed_attack",
    ):

        include_best(
            lambda signature, category=category: (
                prepared[0]["responses"][signature].get(
                    "category"
                ) == category
            )
        )

    # ----------------------------------------
    # FILL WITH HIGHEST-THREAT RESPONSES
    # ----------------------------------------

    for signature in ranked:

        if len(selected) >= MAX_RESPONSES:
            break

        if signature not in selected:

            selected.append(signature)

    return selected, len(common)


def evaluate_across_scenarios(
    candidate,
    prepared,
    response_signatures,
    simulations,
    deadline,
    seed,
):

    evaluations = []
    total_trials = 0

    signature = candidate["signature"]

    for scenario in prepared:

        if perf_counter() >= deadline:

            return None, total_trials

        responses = [
            scenario["responses"][response]
            for response in response_signatures
        ]

        result, used = evaluate_candidate(
            scenario["candidates"][signature],
            responses,
            scenario["state"],
            scenario["estimator"],
            simulations=simulations,
            deadline=deadline,
            seed=seed,
        )

        total_trials += used

        if result is None:

            return None, total_trials

        evaluations.append({
            "scenario": scenario["name"],
            **result,
        })

    if len(evaluations) != len(prepared):

        return None, total_trials

    scores = [
        result["risk_adjusted_score"]
        for result in evaluations
    ]

    average = mean(scores)

    worst = min(scores)

    robust_score = (
        (1 - WORST_SCENARIO_WEIGHT) * average
        + WORST_SCENARIO_WEIGHT * worst
    )

    return {
        "signature": signature,

        "actions": evaluations[0]["actions"],

        "category": candidate["category"],

        "robust_score": round(robust_score, 4),

        "mean_scenario_score": round(average, 4),

        "worst_scenario_score": round(worst, 4),

        "scenario_score_range": [
            round(min(scores), 4),
            round(max(scores), 4),
        ],

        "expected_ally_knockouts": round(
            mean(
                result["expected_ally_knockouts"]
                for result in evaluations
            ),
            4,
        ),

        "expected_opponent_knockouts": round(
            mean(
                result["expected_opponent_knockouts"]
                for result in evaluations
            ),
            4,
        ),

        "scenario_results": [
            {
                "scenario": result["scenario"],

                "risk_adjusted_score":
                    result["risk_adjusted_score"],

                "worst_response_score":
                    result["worst_response_score"],

                "worst_response":
                    result["worst_response"],

                "expected_ally_knockouts":
                    result["expected_ally_knockouts"],

                "expected_opponent_knockouts":
                    result["expected_opponent_knockouts"],

                "uncertainty":
                    result["uncertainty_events_per_turn"],

                "behavior_weighting":
                    result.get("behavior_weighting", {}),

            }

            for result in evaluations
        ],

        "scenarios_evaluated": len(evaluations),

        "responses_per_scenario": len(
            response_signatures
        ),

        "simulations_per_response": simulations,

        "total_simulations": total_trials,

    }, total_trials


def search_uncertain_actions(
    raw_state,
    memory,
    *,
    time_budget=3.0,
    seed=1000,
):

    if time_budget <= 0:

        return unavailable(
            "No remaining search time."
        )

    started = perf_counter()

    deadline = started + time_budget

    observation = raw_state.get(
        "observation"
    ) or {}

    scenarios = attach_move_hypotheses(
        observation,

        build_scenario_memories(
            observation,
            memory,
        ),
    )

    if not scenarios.get("available"):

        return unavailable(
            scenarios.get(
                "reason",
                "Cannot construct hypothetical scenarios.",
            )
        )

    prepared = []

    for scenario in scenarios["scenarios"]:

        if perf_counter() >= deadline:

            return unavailable(
                "Scenario preparation exceeded budget."
            )

        result = prepare_scenario(
            raw_state,
            scenario,
        )

        if not result["available"]:

            return unavailable(
                result["reason"],
                scenario=scenario["name"],
            )

        prepared.append(result)

    candidates, common_count = (
        select_common_candidates(prepared)
    )

    responses, common_response_count = (
        select_common_responses(prepared)
    )

    if not candidates:

        return unavailable(
            "No common supported allied actions."
        )

    if not responses:

        return unavailable(
            "No common supported opponent responses."
        )

    broad_results = []
    refined_results = []
    total_simulations = 0

    broad_deadline = min(
        deadline,

        perf_counter()
        + 0.70 * max(
            0,
            deadline - perf_counter(),
        ),
    )

    # Evaluate every retained candidate across
    # every scenario before adding a ranking.
    for candidate in candidates:

        result, used = evaluate_across_scenarios(
            candidate,
            prepared,
            responses,
            BROAD_TRIALS,
            broad_deadline,
            seed,
        )

        total_simulations += used

        if result is None:
            break

        broad_results.append(result)

    broad_results.sort(
        key=lambda item: item["robust_score"],
        reverse=True,
    )

    # A single completed action does not establish
    # a comparative tactical ranking.
    if len(broad_results) < 2:

        return unavailable(
            "Insufficient comparable candidates.",
            broad_candidates_completed=len(
                broad_results
            ),
            total_simulations=total_simulations,
            elapsed_seconds=round(
                perf_counter() - started, 4
            ),
        )

    candidate_map = {
        candidate["signature"]: candidate
        for candidate in candidates
    }

    refinement_target = min(
        REFINEMENT_CANDIDATES,
        len(broad_results),
    )

    for preliminary in broad_results[
        :refinement_target
    ]:

        result, used = evaluate_across_scenarios(
            candidate_map[
                preliminary["signature"]
            ],
            prepared,
            responses,
            REFINEMENT_TRIALS,
            deadline,
            seed + 1000000,
        )

        total_simulations += used

        if result is None:
            break

        refined_results.append(result)

    refined_results.sort(
        key=lambda item: item["robust_score"],
        reverse=True,
    )

    refinement_complete = (
        len(refined_results)
        == refinement_target
    )

    rankings = (
        refined_results

        if refinement_complete

        else broad_results
    )

    elapsed = perf_counter() - started

    return {
        "available": True,

        "rankings": rankings,

        "ranking_stage": (
            "refined"
            if refinement_complete
            else "broad"
        ),

        "estimated_species":
            scenarios["estimated_species"],

        "scenario_names": [
            scenario["name"]
            for scenario in prepared
        ],

        "move_hypotheses":
            scenarios["move_hypotheses"],

        "stat_estimates": {
            scenario["name"]: scenario["estimates"]

            for scenario in scenarios["scenarios"]
        },

        "common_supported_candidates": common_count,

        "shortlisted_candidates": len(candidates),

        "broad_candidates_completed": len(
            broad_results
        ),

        "broad_search_complete": (
            len(broad_results) == len(candidates)
        ),

        "refined_candidates_completed": len(
            refined_results
        ),

        "refinement_complete": refinement_complete,

        "common_supported_responses":
            common_response_count,

        "selected_response_count": len(responses),

        "selected_responses": [
            compact_response(
                prepared[0]["responses"][signature]
            )

            for signature in responses
        ],

        "total_simulations": total_simulations,

        "elapsed_seconds": round(elapsed, 4),

        "time_budget_seconds": time_budget,

        "budget_exceeded": elapsed > time_budget,

        "assumptions": scenarios["assumptions"] + [
            "Rankings are conditional on hypothetical "
            "opponent statistics and actions.",

            "Unknown held-item effects are not fully modeled.",

            "Only common supported responses are evaluated.",

            "Unmodeled opponent actions may be more dangerous.",

            "Scenario weights are not calibrated probabilities.",

            "Opponent responses within each scenario "
            "use blended behavior-informed heuristic weights "
            "when sufficient observed evidence exists.",


            "Worst statistical scenario receives 30% weight.",

            "Incomplete candidates are excluded from rankings.",

            "Scores are not match win probabilities.",

            "The LLM retains final strategic responsibility.",
        ],
    }
