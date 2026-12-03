"""Risk-aware tactical search for Pokemon doubles.

Numerical simulations provide evidence for the LLM.
They do not replace its final strategic judgment.
"""

from __future__ import annotations

from itertools import product
from collections import Counter

from examples.llm.pokemon_stats import normalize


MAX_ALLIED_PAIRS = 32

PROTECTION_MOVES = {
    "protect",
    "detect",
    "spikyshield",
    "kingsshield",
    "banefulbunker",
}

SPEED_CONTROL_MOVES = {
    "tailwind",
    "trickroom",
    "icywind",
    "electroweb",
    "bleakwindstorm",
}

DISRUPTION_MOVES = {
    "fakeout",
    "taunt",
    "knockoff",
    "rockslide",
}


def action_signature(action):

    return (
        action["actor"],
        action.get("option"),
        action.get("target"),
        normalize(action.get("move")),
    )


def classify_allied_pair(actions):

    moves = [
        normalize(action.get("move"))
        for action in actions
    ]

    protection_count = sum(
        move in PROTECTION_MOVES
        for move in moves
    )

    if protection_count == len(actions):

        return "double_protect"

    if protection_count:

        return "defensive_attack"

    if any(
        move in SPEED_CONTROL_MOVES
        for move in moves
    ):

        return "speed_control"

    if any(
        move in DISRUPTION_MOVES
        for move in moves
    ):

        return "disruption"

    attacks = [
        action
        for action in actions
        if action["type"] == "attack"
    ]

    if len(attacks) == len(actions):

        target_sets = [

            {
                target

                for target in action.get(
                    "damage_by_target", {}
                )

                if target.startswith("enemy")
            }

            for action in attacks
        ]

        shared = set.intersection(
            *target_sets
        )

        if shared:

            return "concentrated_attack"

        return "distributed_attack"

    return "mixed"


def estimate_pair_heuristic(
    actions,
    combatants,
):

    score = 0.0

    expected_damage = Counter()

    ko_probabilities = {}

    protected = {
        action["actor"]

        for action in actions

        if normalize(
            action.get("move")
        ) in PROTECTION_MOVES
    }

    for action in actions:

        move = normalize(
            action.get("move")
        )

        if action["type"] == "support":

            if move in PROTECTION_MOVES:

                score += 10

            elif move in {
                "tailwind",
                "trickroom",
            }:

                score += 25

            elif move == "taunt":

                score += 10

        if move in {
            "icywind",
            "electroweb",
        }:

            score += 15

        if move == "fakeout":

            score += 20

        for target_id, damage in (
            action.get(
                "damage_by_target", {}
            ).items()
        ):

            target = combatants[
                target_id
            ]

            useful = damage.get(
                "expected_useful_damage",
                damage.get(
                    "expected_damage", 0
                ),
            )

            ko_probability = damage.get(
                "estimated_ko_probability",
                0,
            )

            if target["side"] == "ally":

                if target_id in protected:

                    continue

                score -= (
                    100 * useful
                    / target["max_hp"]
                )

                score -= 80 * ko_probability

                continue

            expected_damage[
                target_id
            ] += useful

            ko_probabilities[
                target_id
            ] = max(
                ko_probabilities.get(
                    target_id, 0
                ),

                ko_probability,
            )

    for target_id, damage in (
        expected_damage.items()
    ):

        target = combatants[target_id]

        useful = min(
            damage,
            target["hp"],
        )

        score += (
            100 * useful
            / target["max_hp"]
        )

        score += (
            80
            * ko_probabilities[target_id]
        )

    moves = [
        normalize(action.get("move"))
        for action in actions
    ]

    # Duplicate field-setting moves usually
    # waste one Pokemon's action.

    if moves.count("tailwind") > 1:

        score -= 50

    if moves.count("trickroom") > 1:

        score -= 60

    return round(score, 4)


def generate_allied_pairs(
    simulation_state,
    max_pairs=MAX_ALLIED_PAIRS,
):

    if max_pairs < 1:

        raise ValueError(
            "max_pairs must be positive"
        )

    if not simulation_state["complete"]:

        return {
            "pairs": [],
            "total_supported_pairs": 0,
            "total_legal_pairs": 0,
            "unsupported_actions": [],
            "category_counts": {},
            "reason": "Incomplete combatant state.",
        }

    combatants = simulation_state[
        "combatants"
    ]

    actions_by_actor = simulation_state[
        "allied_actions"
    ]

    expected_actors = sorted(
        identifier

        for identifier, pokemon
        in combatants.items()

        if pokemon["side"] == "ally"

        and not pokemon["fainted"]
    )

    supported_by_actor = []

    unsupported_actions = []

    total_legal_pairs = 1

    for actor in expected_actors:

        actions = actions_by_actor.get(
            actor, []
        )

        total_legal_pairs *= len(
            actions
        )

        supported = []

        seen = set()

        for action in actions:

            signature = action_signature(
                action
            )

            if signature in seen:

                continue

            seen.add(signature)

            if (
                normalize(action.get("move")) == "taunt"

                and any(
                    target.startswith("ally")

                    for target in (
                        action.get("support_targets") or []
                    )
                )
            ):

                unsupported_actions.append({
                    "actor": actor,
                    "option": action.get("option"),
                    "target": action.get("target"),
                    "move": action.get("move"),
                    "notes": [
                        "Intentional allied Taunt excluded "
                        "from tactical search."
                    ],
                })

                continue

            if action["supported"]:

                supported.append(action)

            else:

                unsupported_actions.append({
                    "actor": actor,

                    "option": action.get(
                        "option"
                    ),

                    "target": action.get(
                        "target"
                    ),

                    "move": action.get(
                        "move"
                    ),

                    "notes": action.get(
                        "notes", []
                    ),
                })

        supported_by_actor.append(
            supported
        )

    if (
        not supported_by_actor

        or not all(supported_by_actor)
    ):

        return {
            "pairs": [],
            "total_supported_pairs": 0,
            "total_legal_pairs": total_legal_pairs,

            "unsupported_actions": (
                unsupported_actions
            ),

            "category_counts": {},

            "reason": (
                "Missing supported action "
                "for an active ally."
            ),
        }

    candidates = []

    for actions in product(
        *supported_by_actor
    ):

        actions = list(actions)

        if len({
            action["actor"]
            for action in actions
        }) != len(actions):

            continue

        candidates.append({
            "actions": actions,

            "signature": tuple(
                action_signature(action)
                for action in actions
            ),

            "category": classify_allied_pair(
                actions
            ),

            "heuristic_score": (
                estimate_pair_heuristic(
                    actions,
                    combatants,
                )
            ),
        })

    candidates.sort(
        key=lambda candidate: (
            candidate["heuristic_score"]
        ),

        reverse=True,
    )

    selected = []

    selected_signatures = set()

    represented_categories = set()

    # Reserve the best candidate from each
    # available tactical category.

    for candidate in candidates:

        category = candidate["category"]

        if category in represented_categories:

            continue

        if len(selected) >= max_pairs:

            break

        selected.append(candidate)

        selected_signatures.add(
            candidate["signature"]
        )

        represented_categories.add(
            category
        )

    # Fill the remaining budget with the
    # highest-scoring remaining candidates.

    for candidate in candidates:

        if len(selected) >= max_pairs:

            break

        if candidate["signature"] in (
            selected_signatures
        ):

            continue

        selected.append(candidate)

        selected_signatures.add(
            candidate["signature"]
        )

    selected.sort(
        key=lambda candidate: (
            candidate["heuristic_score"]
        ),

        reverse=True,
    )

    return {
        "pairs": selected,

        "total_supported_pairs": len(
            candidates
        ),

        "total_legal_pairs": total_legal_pairs,

        "unsupported_actions": (
            unsupported_actions
        ),

        "category_counts": dict(
            Counter(
                pair["category"]

                for pair in selected
            )
        ),

        "reason": None,
    }


# ============================================================
# TWO-STAGE MONTE CARLO SEARCH
# ============================================================

from statistics import mean
from time import perf_counter

from examples.llm.pokemon_turn_simulator import (
    evaluate_turn,
)

from examples.llm.pokemon_dynamic_damage import (
    DynamicDamageEstimator,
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


BROAD_SIMULATIONS = 4

REFINEMENT_SIMULATIONS = 32

REFINEMENT_CANDIDATES = 4

DEFAULT_SEARCH_SECONDS = 3.0

WORST_RESPONSE_WEIGHT = 0.30


UNCERTAINTY_EVENTS = {
    "dynamic_damage_fallback",
    "unmodeled_action",
    "unmodeled_retarget",
    "uncertain_sash_consumption",
    "approximate_multihit_stamina",
}


def compact_action(action):

    return {
        "actor": action["actor"],
        "option": action.get("option"),
        "target": action.get("target"),
        "move": action.get("move"),
    }


def compact_response(response):

    return [
        {
            "actor": action["actor"],

            "move": action.get("move"),

            "targets": list(
                action.get("damage_by_target") or {}
            ),

            "support_targets": action.get(
                "support_targets", []
            ),
        }

        for action in response["actions"]
    ]


from examples.llm.pokemon_response_weights import (
    build_behavior_response_weights,
    weighted_mean,
)


def evaluate_candidate(
    candidate,
    responses,
    simulation_state,
    estimator,
    simulations,
    deadline,
    seed=1000,
):

    outcomes = []

    completed_trials = 0

    for index, response in enumerate(responses):

        # Do not start a new simulation batch
        # after exhausting the search budget.

        if perf_counter() >= deadline:

            return None, completed_trials

        outcome = evaluate_turn(
            simulation_state["combatants"],

            candidate["actions"]
            + response["actions"],

            simulations=simulations,

            seed=seed + index * 10000,

            trick_room=simulation_state[
                "trick_room"
            ],

            tailwind_sides=simulation_state[
                "tailwind_sides"
            ],

            damage_estimator=estimator,

            deadline=deadline,
        )

        completed_trials += outcome["simulations"]

        if not outcome["complete"]:

            return None, completed_trials

        outcomes.append({
            "response": compact_response(
                response
            ),

            **outcome,
        })

    if not outcomes:

        return None, completed_trials

    weight_result = build_behavior_response_weights(
        responses,
        simulation_state,
    )

    response_weights = weight_result["weights"]

    def response_mean(values):

        values = list(values)

        if not weight_result["adaptation_active"]:

            return mean(values)

        return weighted_mean(
            values,
            response_weights,
        )

    average_score = response_mean(
        outcome["mean_score"]

        for outcome in outcomes
    )

    worst = min(
        outcomes,

        key=lambda outcome: (
            outcome["mean_score"]
        ),
    )

    risk_adjusted = (
        (1 - WORST_RESPONSE_WEIGHT)
        * average_score

        + WORST_RESPONSE_WEIGHT
        * worst["mean_score"]
    )

    uncertainty_events = {}

    for event in UNCERTAINTY_EVENTS:

        frequency = response_mean(
            outcome[
                "mean_events_per_trial"
            ].get(event, 0)

            for outcome in outcomes
        )

        if frequency > 0:

            uncertainty_events[event] = round(
                frequency, 6
            )

    return {
        "signature": candidate["signature"],

        "actions": [
            compact_action(action)

            for action in candidate["actions"]
        ],

        "category": candidate["category"],

        "heuristic_score": (
            candidate["heuristic_score"]
        ),

        "risk_adjusted_score": round(
            risk_adjusted, 4
        ),

        "average_score": round(
            average_score, 4
        ),

        "worst_response_score": round(
            worst["mean_score"], 4
        ),

        "worst_response": worst["response"],

        "expected_ally_knockouts": round(
            response_mean(
                outcome[
                    "expected_ally_knockouts"
                ]

                for outcome in outcomes
            ), 4
        ),

        "expected_opponent_knockouts": round(
            response_mean(
                outcome[
                    "expected_opponent_knockouts"
                ]

                for outcome in outcomes
            ), 4
        ),

        "mean_ally_hp_loss": round(
            response_mean(
                outcome["mean_ally_hp_loss"]

                for outcome in outcomes
            ), 4
        ),

        "mean_opponent_hp_loss": round(
            response_mean(
                outcome["mean_opponent_hp_loss"]

                for outcome in outcomes
            ), 4
        ),

        "probability_positive_score": round(
            response_mean(
                outcome[
                    "probability_positive_score"
                ]

                for outcome in outcomes
            ), 4
        ),

        "probability_negative_score": round(
            response_mean(
                outcome[
                    "probability_negative_score"
                ]

                for outcome in outcomes
            ), 4
        ),

        "uncertainty_events_per_turn": (
            uncertainty_events
        ),

        "behavior_weighting": {

            "active": weight_result[
                "adaptation_active"
            ],

            "actors": weight_result["actors"],

            "response_weights": [
                round(weight, 6)

                for weight in response_weights
            ],
        },

        "responses_evaluated": len(outcomes),

        "simulations_per_response": simulations,

        "total_simulations": completed_trials,

    }, completed_trials


def search_tactical_actions(
    raw_state,
    memory,
    *,
    max_pairs=MAX_ALLIED_PAIRS,
    broad_simulations=BROAD_SIMULATIONS,
    refinement_simulations=REFINEMENT_SIMULATIONS,
    refinement_candidates=REFINEMENT_CANDIDATES,
    time_budget=DEFAULT_SEARCH_SECONDS,
    seed=1000,
):

    if time_budget <= 0:

        raise ValueError(
            "time_budget must be positive"
        )

    if min(
        max_pairs,
        broad_simulations,
        refinement_simulations,
        refinement_candidates,
    ) < 1:

        raise ValueError(
            "Search counts must be positive"
        )

    started = perf_counter()

    deadline = started + time_budget

    simulation_state = adapt_battle(
        raw_state,
        memory,
    )

    if not simulation_state["complete"]:

        return {
            "available": False,

            "reason": (
                "Incomplete combatant reconstruction."
            ),

            "rankings": [],

            "missing_combatants": (
                simulation_state.get(
                    "missing_combatants", []
                )
            ),
        }

    allied = generate_allied_pairs(
        simulation_state,

        max_pairs=max_pairs,
    )

    if not allied["pairs"]:

        return {
            "available": False,

            "reason": allied["reason"],

            "rankings": [],
        }

    opponent_analysis = analyze_opponent_threats(
        simulation_state["observation"],
        memory,
    )

    hypotheses = generate_opponent_pairs(
        opponent_analysis,

        simulation_state["observation"],
    )

    converted = convert_opponent_pairs(
        hypotheses["pairs"],

        memory,

        simulation_state,
    )

    responses = [
        response

        for response in converted

        if response["supported"]
    ]

    unsupported_responses = [
        compact_response(response)

        for response in converted

        if not response["supported"]
    ]

    if not responses:

        return {
            "available": False,

            "reason": (
                "No fully supported opponent responses."
            ),

            "rankings": [],

            "unsupported_responses": (
                unsupported_responses
            ),
        }

    estimator = DynamicDamageEstimator(
        simulation_state["observation"],
        memory,
    )

    broad_results = []

    refined_results = []

    total_trials = 0

    broad_trials = 0

    refinement_trials = 0

    # Reserve approximately 65% of the remaining
    # search budget for broad candidate evaluation.

    broad_deadline = min(
        deadline,

        perf_counter()
        + 0.65 * max(
            0,
            deadline - perf_counter(),
        ),
    )

    # ========================================================
    # STAGE 1: BROAD SEARCH
    # ========================================================

    for candidate in allied["pairs"]:

        result, used_trials = evaluate_candidate(
            candidate,

            responses,

            simulation_state,

            estimator,

            simulations=broad_simulations,

            deadline=broad_deadline,

            seed=seed,
        )

        broad_trials += used_trials

        total_trials += used_trials

        if result is None:

            break

        broad_results.append(result)

    broad_results.sort(
        key=lambda result: (
            result["risk_adjusted_score"]
        ),

        reverse=True,
    )

    # ========================================================
    # STAGE 2: REFINEMENT
    # ========================================================

    candidates_by_signature = {
        candidate["signature"]: candidate

        for candidate in allied["pairs"]
    }

    for preliminary in broad_results[
        :refinement_candidates
    ]:

        candidate = candidates_by_signature[
            preliminary["signature"]
        ]

        result, used_trials = evaluate_candidate(
            candidate,

            responses,

            simulation_state,

            estimator,

            simulations=refinement_simulations,

            deadline=deadline,

            seed=seed + 1000000,
        )

        refinement_trials += used_trials

        total_trials += used_trials

        if result is None:

            break

        refined_results.append(result)

    refined_results.sort(
        key=lambda result: (
            result["risk_adjusted_score"]
        ),

        reverse=True,
    )

    # Keep broad and refined rankings separate.
    # Different simulation budgets have different
    # statistical uncertainty.

    refinement_finished = (
        bool(refined_results)

        and len(refined_results) == min(
            refinement_candidates,
            len(broad_results),
        )
    )

    rankings = (
        refined_results
        if refinement_finished
        else broad_results
    )

    elapsed = perf_counter() - started

    coverage = (
        len(responses)
        / max(1, len(converted))
    )

    return {
        "available": bool(rankings),

        "reason": (
            None
            if rankings
            else "Search budget exhausted."
        ),

        "rankings": rankings,

        "broad_rankings": broad_results,

        "refined_rankings": refined_results,

        "ranking_stage": (
            "refined"
            if refinement_finished
            else "broad"
        ),

        "total_legal_pairs": (
            allied["total_legal_pairs"]
        ),

        "total_supported_pairs": (
            allied["total_supported_pairs"]
        ),

        "shortlisted_pairs": len(
            allied["pairs"]
        ),

        "broad_candidates_completed": len(
            broad_results
        ),

        "refined_candidates_completed": len(
            refined_results
        ),

        "broad_search_complete": (
            len(broad_results)
            == len(allied["pairs"])
        ),

        "refinement_complete": (
            len(refined_results)
            == min(
                refinement_candidates,
                len(broad_results),
            )
        ),

        "opponent_responses_enumerated": (
            hypotheses["total_pairs"]
        ),

        "opponent_responses_shortlisted": len(
            converted
        ),

        "opponent_responses_supported": len(
            responses
        ),

        "opponent_response_coverage": round(
            coverage, 4
        ),

        "unsupported_responses": (
            unsupported_responses
        ),

        "unsupported_allied_actions": (
            allied["unsupported_actions"]
        ),

        "total_simulations": total_trials,

        "broad_simulations_completed": (
            broad_trials
        ),

        "refinement_simulations_completed": (
            refinement_trials
        ),

        "elapsed_seconds": round(
            elapsed, 4
        ),

        "time_budget_seconds": time_budget,

        "budget_exceeded": (
            elapsed > time_budget
        ),

        "cache": estimator.summary(),

        "assumptions": [
            "Opponent responses use blended uniform and observed-behavior heuristic weights when sufficient evidence exists.",
            "Worst response receives 30% score weight.",
            "Only supported actions are simulated.",
            "Switching and redirection are incomplete.",
            "Scores describe one-turn tactical outcomes, "
            "not estimated match win probabilities.",
            "Search rankings are advisory.",
        ],
    }
