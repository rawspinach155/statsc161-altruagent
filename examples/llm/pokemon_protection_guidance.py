"""Protection-aware strategic guidance for Pokemon V8.1.

All opponent behavior information is derived from
the current agent's current battle observations.

Numerical guidance remains advisory.
"""

from __future__ import annotations

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_opponent_behavior import (
    OpponentBehavior,
)

from examples.llm.pokemon_response_weights import (
    estimate_protect_attempt_rate,
)


PROTECTION_STRATEGY = [

    "Treat tactical rankings as your primary numerical "
    "evidence for immediate battle decisions.",

    "Prefer the strongest supported tactical candidates "
    "when their advantage is substantial and their "
    "assumptions are appropriate.",

    "Deviate from strong tactical recommendations only "
    "for a concrete strategic reason, such as switching, "
    "unsupported mechanics, future positioning, or "
    "an important setup opportunity.",

    "Do not assume that Protect remains active from "
    "the previous turn. Protection normally expires "
    "at the end of the turn it was used.",

    "An opponent that frequently attempts Protect may "
    "waste both of your attacks if you double target it. "
    "Compare split attacks, targeting its partner, "
    "setup, and other supported tactical alternatives.",

    "Do not automatically avoid an opponent that "
    "previously protected. Consecutive Protect attempts "
    "may have substantially lower success probability.",

    "Ordinary spread attacks such as Earthquake, "
    "Rock Slide, Icy Wind, and Dazzling Gleam do not "
    "bypass ordinary Protect.",

    "Only rely on protection-bypassing mechanics "
    "when the relevant move and ability actually "
    "support them.",

    "Do not repeatedly use Protect without a concrete "
    "benefit such as partner damage, field expiration, "
    "recovery, or improved positioning.",

    "Avoid sacrificing a vulnerable Pokemon merely "
    "to establish Tailwind or another setup effect "
    "when a stronger survival-oriented action exists.",

    "When one attack is sufficient for a reliable KO, "
    "consider using the partner's action elsewhere "
    "instead of wasting additional damage.",

    "Behavior-informed response weights are heuristic "
    "estimates, not known opponent intentions.",

    "Never treat hypothetical opponent moves as "
    "confirmed legal moves.",

    "Your final decision must use the original "
    "legal action options and targets.",

]


def build_protection_guidance(observation):

    behavior = OpponentBehavior(observation)

    profiles = behavior.summarize_active(
        observation
    )

    opponents = []

    for pokemon in (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    ):

        if not isinstance(pokemon, dict):
            continue

        if pokemon.get("fainted"):
            continue

        if pokemon.get(
            "current_hp_fraction", 1.0
        ) == 0:
            continue

        species = normalize(
            pokemon.get("species")
        )

        if species not in profiles:
            continue

        profile = profiles[species]

        estimate = estimate_protect_attempt_rate(
            profile,
            pokemon,
            current_turn=behavior.turn,
        )

        # Avoid presenting a behavioral probability
        # as meaningful when Protect has not
        # actually been observed.

        if not profile["protect_revealed"]:
            continue

        streak = profile[
            "consecutive_protect_attempts"
        ]

        attempt_rate = (
            estimate["attempt_rate"]
            if estimate is not None
            else None
        )

        success_given_attempt = profile[
            "conditional_success_estimate"
        ]

        estimated_success = (
            attempt_rate * success_given_attempt
            if attempt_rate is not None
            else None
        )

        warnings = []

        if streak:

            warnings.append(
                "Consecutive Protect attempts "
                "have reduced estimated success."
            )

        if (
            attempt_rate is not None
            and attempt_rate >= 0.35
            and streak == 0
        ):

            warnings.append(
                "Repeated focus fire may be "
                "vulnerable to another Protect."
            )

        if profile["observed_blocked_attacks"] >= 2:

            warnings.append(
                "This opponent has previously "
                "blocked multiple attacks."
            )

        transitions = profile["transitions"]

        after_other = transitions["after_other"]

        after_protect = transitions["after_protect"]

        if (
            after_other["total"] >= 2
            and after_protect["total"] >= 2
            and (
                after_other["protect"]
                / after_other["total"]
            ) >= 0.6
            and (
                after_protect["protect"]
                / after_protect["total"]
            ) <= 0.4
        ):

            warnings.append(
                "Observed history suggests "
                "alternating defensive behavior."
            )

        opponents.append({

            "species": species,

            "observed_moves": profile[
                "observed_moves"
            ],

            "protect_attempts": profile[
                "protect_attempts"
            ],

            "recent_moves": profile[
                "recent_moves"
            ],

            "blocked_attacks_observed": profile[
                "observed_blocked_attacks"
            ],

            "consecutive_protect_attempts": streak,

            "heuristic_attempt_rate": (
                round(attempt_rate, 3)
                if attempt_rate is not None
                else None
            ),

            "success_given_attempt": round(
                success_given_attempt, 3
            ),

            "heuristic_successful_protection_rate": (
                round(estimated_success, 3)
                if estimated_success is not None
                else None
            ),

            "warnings": warnings,

        })

    return {

        "available": behavior.available,

        "opponents_with_revealed_protection": (
            opponents
        ),

        "instruction": (
            "Compare tactical alternatives rather "
            "than automatically attacking or avoiding "
            "a previously protected opponent."
        ),

        "note": (
            "Behavior estimates are heuristic. "
            "Actual opponent decisions are unknown."
        ),
    }
