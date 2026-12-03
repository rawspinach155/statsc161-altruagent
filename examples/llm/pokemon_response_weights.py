"""Behavior-informed opponent response weighting.

Weights describe tactical hypotheses, not calibrated
probabilities of actual opponent decisions.

Protect attempt likelihood is modeled separately
from Protect execution success.
"""

from __future__ import annotations

from math import prod

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_opponent_behavior import (
    OpponentBehavior,
    PROTECTION_MOVES,
)


ADAPTIVE_BLEND = 0.50

MIN_OBSERVATIONS = 2

MIN_ATTEMPT_RATE = 0.05

MAX_ATTEMPT_RATE = 0.80

MIN_LIKELIHOOD_RATIO = 0.25

MAX_LIKELIHOOD_RATIO = 4.0


def clamp(value, lower, upper):

    return max(lower, min(upper, value))


def estimate_protect_attempt_rate(
    profile,
    pokemon=None,
    current_turn=None,
):

    pokemon = pokemon or {}

    observations = profile.get(
        "observed_moves", 0
    )

    if observations < MIN_OBSERVATIONS:

        return None

    base = float(
        profile["smoothed_protect_rate"]
    )

    # Condition on the previous move when
    # enough transition evidence exists.

    last_move = profile.get("last_move")

    last_turn = profile.get("last_move_turn")

    immediately_previous = (
        current_turn is not None
        and last_turn == current_turn - 1
    )

    transition_used = False

    if last_move and immediately_previous:

        group = (
            "after_protect"
            if last_move in PROTECTION_MOVES
            else "after_other"
        )

        transition = profile.get(
            "transitions", {}
        ).get(group, {})

        n = transition.get("total", 0)

        k = transition.get("protect", 0)

        if n >= 2:

            # Shrink the conditional estimate
            # toward the overall behavior estimate.

            conditional = (
                k + 4 * base
            ) / (n + 4)

            confidence = n / (n + 4)

            base = (
                (1 - confidence) * base
                + confidence * conditional
            )

            transition_used = True

    # Low HP may encourage defensive play,
    # but only modestly alter the estimate.

    hp = pokemon.get(
        "current_hp_fraction"
    )

    if hp is not None and hp < 0.35:

        base += 0.05

    base = clamp(
        base,
        MIN_ATTEMPT_RATE,
        MAX_ATTEMPT_RATE,
    )

    return {
        "attempt_rate": base,

        "observations": observations,

        "transition_used": transition_used,

        "protect_revealed": profile.get(
            "protect_revealed", False
        ),

        "conditional_success_estimate": profile.get(
            "conditional_success_estimate", 1.0
        ),
    }


def protection_pattern(response):

    return {

        action["actor"]

        for action in response.get("actions", [])

        if normalize(action.get("move"))
        in PROTECTION_MOVES
    }


def calculate_response_weights(
    responses,
    actor_profiles,
    blend=ADAPTIVE_BLEND,
):

    if not 0 <= blend <= 1:

        raise ValueError(
            "blend must be between 0 and 1"
        )

    n = len(responses)

    if not n:

        return {
            "weights": [],
            "adaptive_weights": [],
            "actors": {},
            "adaptation_active": False,
        }

    uniform = 1.0 / n

    patterns = [
        protection_pattern(response)
        for response in responses
    ]

    modeled = {}

    # Determine the original Protect response
    # mass induced by the selected hypothesis set.

    for actor, profile in actor_profiles.items():

        if profile is None:
            continue

        baseline = sum(
            actor in pattern
            for pattern in patterns
        ) / n

        # Reweight only when both Protect and
        # non-Protect responses are represented.

        if baseline <= 0 or baseline >= 1:

            continue

        desired = clamp(
            float(profile["attempt_rate"]),
            MIN_ATTEMPT_RATE,
            MAX_ATTEMPT_RATE,
        )

        modeled[actor] = {

            **profile,

            "baseline_protect_mass": baseline,

            "desired_protect_mass": desired,
        }

    if not modeled:

        return {
            "weights": [uniform] * n,

            "adaptive_weights": [uniform] * n,

            "actors": {},

            "adaptation_active": False,
        }

    # Reweight responses relative to their
    # original representation in the search.

    scores = []

    for pattern in patterns:

        ratios = []

        for actor, profile in modeled.items():

            baseline = profile[
                "baseline_protect_mass"
            ]

            desired = profile[
                "desired_protect_mass"
            ]

            if actor in pattern:

                ratio = desired / baseline

            else:

                ratio = (
                    (1 - desired)
                    / (1 - baseline)
                )

            ratios.append(
                clamp(
                    ratio,
                    MIN_LIKELIHOOD_RATIO,
                    MAX_LIKELIHOOD_RATIO,
                )
            )

        scores.append(prod(ratios))

    total = sum(scores)

    adaptive = [
        score / total
        for score in scores
    ]

    weights = [

        (1 - blend) * uniform
        + blend * weight

        for weight in adaptive
    ]

    total_weight = sum(weights)

    weights = [
        weight / total_weight
        for weight in weights
    ]

    for actor, profile in modeled.items():

        profile["final_protect_mass"] = sum(

            weight

            for pattern, weight in zip(
                patterns, weights
            )

            if actor in pattern
        )

    return {
        "weights": weights,

        "adaptive_weights": adaptive,

        "actors": modeled,

        "adaptation_active": True,
    }


def weighted_mean(values, weights):

    if not values:

        raise ValueError("No values")

    if len(values) != len(weights):

        raise ValueError(
            "Values and weights differ in length"
        )

    total = sum(weights)

    if total <= 0:

        raise ValueError(
            "Weights must have positive total"
        )

    return sum(

        value * weight

        for value, weight in zip(
            values, weights
        )

    ) / total


def build_behavior_response_weights(
    responses,
    simulation_state,
):

    observation = simulation_state.get(
        "observation"
    ) or {}

    behavior = OpponentBehavior(
        observation
    )

    profiles = {}

    if behavior.available:

        combatants = simulation_state.get(
            "combatants", {}
        )

        for actor, combatant in combatants.items():

            if not str(actor).startswith("enemy"):

                continue

            original = combatant.get(
                "original_observation"
            ) or {}

            species = original.get("species")

            # Fall back to the visible active slot,
            # not any external or historical catalog.

            if not species:

                try:

                    slot = int(
                        str(actor).removeprefix(
                            "enemy"
                        )
                    )

                    active = observation.get(
                        "opponent_active_pokemon"
                    ) or []

                    original = active[slot] or {}

                    species = original.get(
                        "species"
                    )

                except (
                    ValueError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ):

                    continue

            if not species:

                continue

            profile = behavior.summarize(
                species
            )

            estimate = estimate_protect_attempt_rate(
                profile,

                original,

                current_turn=behavior.turn,
            )

            if estimate is not None:

                profiles[actor] = {
                    "species": normalize(species),
                    **estimate,
                }

    return calculate_response_weights(
        responses,

        profiles,
    )
