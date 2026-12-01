
"""Analytical tools for competitive Pokemon VGC doubles.

Provides deterministic type-effectiveness calculations
to supplement the LLM's strategic decision-making.
"""

from __future__ import annotations


# ============================================================
# POKEMON TYPE CHART
# ============================================================

POKEMON_TYPES = (
    "normal",
    "fire",
    "water",
    "electric",
    "grass",
    "ice",
    "fighting",
    "poison",
    "ground",
    "flying",
    "psychic",
    "bug",
    "rock",
    "ghost",
    "dragon",
    "dark",
    "steel",
    "fairy",
)


# Attack type -> defending type -> damage multiplier.
# Matchups not explicitly listed have a multiplier of 1.0.

TYPE_CHART = {
    "normal": {
        "rock": 0.5,
        "steel": 0.5,
        "ghost": 0.0,
    },

    "fire": {
        "fire": 0.5,
        "water": 0.5,
        "grass": 2.0,
        "ice": 2.0,
        "bug": 2.0,
        "rock": 0.5,
        "dragon": 0.5,
        "steel": 2.0,
    },

    "water": {
        "fire": 2.0,
        "water": 0.5,
        "grass": 0.5,
        "ground": 2.0,
        "rock": 2.0,
        "dragon": 0.5,
    },

    "electric": {
        "water": 2.0,
        "electric": 0.5,
        "grass": 0.5,
        "ground": 0.0,
        "flying": 2.0,
        "dragon": 0.5,
    },

    "grass": {
        "fire": 0.5,
        "water": 2.0,
        "grass": 0.5,
        "poison": 0.5,
        "ground": 2.0,
        "flying": 0.5,
        "bug": 0.5,
        "rock": 2.0,
        "dragon": 0.5,
        "steel": 0.5,
    },

    "ice": {
        "fire": 0.5,
        "water": 0.5,
        "grass": 2.0,
        "ice": 0.5,
        "ground": 2.0,
        "flying": 2.0,
        "dragon": 2.0,
        "steel": 0.5,
    },

    "fighting": {
        "normal": 2.0,
        "ice": 2.0,
        "poison": 0.5,
        "flying": 0.5,
        "psychic": 0.5,
        "bug": 0.5,
        "rock": 2.0,
        "ghost": 0.0,
        "dark": 2.0,
        "steel": 2.0,
        "fairy": 0.5,
    },

    "poison": {
        "grass": 2.0,
        "poison": 0.5,
        "ground": 0.5,
        "rock": 0.5,
        "ghost": 0.5,
        "steel": 0.0,
        "fairy": 2.0,
    },

    "ground": {
        "fire": 2.0,
        "electric": 2.0,
        "grass": 0.5,
        "poison": 2.0,
        "flying": 0.0,
        "bug": 0.5,
        "rock": 2.0,
        "steel": 2.0,
    },

    "flying": {
        "electric": 0.5,
        "grass": 2.0,
        "fighting": 2.0,
        "bug": 2.0,
        "rock": 0.5,
        "steel": 0.5,
    },

    "psychic": {
        "fighting": 2.0,
        "poison": 2.0,
        "psychic": 0.5,
        "dark": 0.0,
        "steel": 0.5,
    },

    "bug": {
        "fire": 0.5,
        "grass": 2.0,
        "fighting": 0.5,
        "poison": 0.5,
        "flying": 0.5,
        "psychic": 2.0,
        "ghost": 0.5,
        "dark": 2.0,
        "steel": 0.5,
        "fairy": 0.5,
    },

    "rock": {
        "fire": 2.0,
        "ice": 2.0,
        "fighting": 0.5,
        "ground": 0.5,
        "flying": 2.0,
        "bug": 2.0,
        "steel": 0.5,
    },

    "ghost": {
        "normal": 0.0,
        "psychic": 2.0,
        "ghost": 2.0,
        "dark": 0.5,
    },

    "dragon": {
        "dragon": 2.0,
        "steel": 0.5,
        "fairy": 0.0,
    },

    "dark": {
        "fighting": 0.5,
        "psychic": 2.0,
        "ghost": 2.0,
        "dark": 0.5,
        "fairy": 0.5,
    },

    "steel": {
        "fire": 0.5,
        "water": 0.5,
        "electric": 0.5,
        "ice": 2.0,
        "rock": 2.0,
        "steel": 0.5,
        "fairy": 2.0,
    },

    "fairy": {
        "fire": 0.5,
        "fighting": 2.0,
        "poison": 0.5,
        "dragon": 2.0,
        "dark": 2.0,
        "steel": 0.5,
    },
}


# ============================================================
# TYPE VALIDATION
# ============================================================

def normalize_type(pokemon_type: str) -> str:
    """Normalize and validate a Pokemon type."""

    normalized = pokemon_type.strip().lower()

    if normalized not in POKEMON_TYPES:
        raise ValueError(
            f"Unknown Pokemon type: {pokemon_type!r}"
        )

    return normalized


def normalize_types(
    pokemon_types: str | list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    """Accept either one type or a collection of types."""

    if isinstance(pokemon_types, str):
        pokemon_types = [pokemon_types]

    normalized = tuple(
        dict.fromkeys(
            normalize_type(t) for t in pokemon_types
        )
    )

    if not normalized:
        raise ValueError(
            "At least one Pokemon type is required."
        )

    return normalized


# ============================================================
# TYPE EFFECTIVENESS
# ============================================================

def type_effectiveness(
    attack_type: str,
    defender_types: str | list[str] | tuple[str, ...],
) -> float:
    """Calculate the combined type-effectiveness multiplier."""

    attack_type = normalize_type(attack_type)
    defender_types = normalize_types(defender_types)

    multiplier = 1.0

    for defender_type in defender_types:
        multiplier *= TYPE_CHART[attack_type].get(
            defender_type,
            1.0,
        )

    return multiplier


def effectiveness_label(multiplier: float) -> str:
    """Convert a multiplier into a readable description."""

    if multiplier == 0:
        return "immune"

    if multiplier > 1:
        return "super effective"

    if multiplier < 1:
        return "not very effective"

    return "neutral"


# ============================================================
# SAME-TYPE ATTACK BONUS (STAB)
# ============================================================

def stab_multiplier(
    attack_type: str,
    attacker_types: str | list[str] | tuple[str, ...],
) -> float:
    """Return the standard same-type attack bonus."""

    attack_type = normalize_type(attack_type)
    attacker_types = normalize_types(attacker_types)

    if attack_type in attacker_types:
        return 1.5

    return 1.0


# ============================================================
# DEFENSIVE MATCHUP ANALYSIS
# ============================================================

def defensive_profile(
    pokemon_types: str | list[str] | tuple[str, ...],
) -> dict:
    """Calculate all type weaknesses and resistances."""

    pokemon_types = normalize_types(pokemon_types)

    weaknesses = {}
    resistances = {}
    immunities = []
    neutral = []

    for attack_type in POKEMON_TYPES:

        multiplier = type_effectiveness(
            attack_type,
            pokemon_types,
        )

        if multiplier == 0:
            immunities.append(attack_type)

        elif multiplier > 1:
            weaknesses[attack_type] = multiplier

        elif multiplier < 1:
            resistances[attack_type] = multiplier

        else:
            neutral.append(attack_type)

    return {
        "types": list(pokemon_types),
        "weaknesses": weaknesses,
        "resistances": resistances,
        "immunities": immunities,
        "neutral": neutral,
    }


# ============================================================
# OFFENSIVE MATCHUP ANALYSIS
# ============================================================

def offensive_matchup(
    attack_type: str,
    attacker_types: str | list[str] | tuple[str, ...],
    defender_types: str | list[str] | tuple[str, ...],
    base_power: float | None = None,
) -> dict:
    """Evaluate the basic offensive value of a damaging move.

    This is a simplified power estimate, not an exact
    damage calculation. Abilities, items, weather, stats,
    terrain and other battle effects are not included.
    """

    effectiveness = type_effectiveness(
        attack_type,
        defender_types,
    )

    stab = stab_multiplier(
        attack_type,
        attacker_types,
    )

    combined_multiplier = effectiveness * stab

    result = {
        "attack_type": normalize_type(attack_type),
        "attacker_types": list(
            normalize_types(attacker_types)
        ),
        "defender_types": list(
            normalize_types(defender_types)
        ),
        "type_effectiveness": effectiveness,
        "effectiveness_label": effectiveness_label(
            effectiveness
        ),
        "stab": stab,
        "combined_multiplier": combined_multiplier,
    }

    if base_power is not None:

        if base_power < 0:
            raise ValueError(
                "Base power cannot be negative."
            )

        result["base_power"] = base_power

        result["effective_power"] = round(
            base_power * combined_multiplier,
            2,
        )

    return result


# ============================================================
# TEAM DEFENSIVE COVERAGE
# ============================================================

def team_defensive_profile(
    team: dict[str, list[str]],
) -> dict:
    """Identify shared team weaknesses and resistances."""

    profiles = {
        species: defensive_profile(types)
        for species, types in team.items()
    }

    coverage = {}

    for attack_type in POKEMON_TYPES:

        weak = []
        resistant = []
        immune = []
        neutral = []

        for species, types in team.items():

            multiplier = type_effectiveness(
                attack_type,
                types,
            )

            if multiplier == 0:
                immune.append(species)

            elif multiplier > 1:
                weak.append(species)

            elif multiplier < 1:
                resistant.append(species)

            else:
                neutral.append(species)

        coverage[attack_type] = {
            "weak": weak,
            "resistant": resistant,
            "immune": immune,
            "neutral": neutral,
        }

    # Types that threaten multiple team members.
    shared_weaknesses = {
        attack_type: details
        for attack_type, details in coverage.items()
        if len(details["weak"]) >= 2
    }

    # Shared weaknesses without a resistant or immune teammate.
    uncovered_weaknesses = {
        attack_type: details
        for attack_type, details in shared_weaknesses.items()
        if not details["resistant"]
        and not details["immune"]
    }

    return {
        "pokemon_profiles": profiles,
        "type_coverage": coverage,
        "shared_weaknesses": shared_weaknesses,
        "uncovered_weaknesses": uncovered_weaknesses,
    }


# ============================================================
# SELF-TESTS
# ============================================================

def run_self_tests() -> None:
    """Verify representative Pokemon type matchups."""

    cases = [
        ("psychic", ["dark", "ice"], 0.0),
        ("fighting", ["dark", "ice"], 4.0),
        ("fire", ["grass"], 2.0),
        ("water", ["dragon", "flying"], 0.5),
        ("ice", ["dragon", "flying"], 4.0),
        ("ground", ["flying", "steel"], 0.0),
        ("electric", ["ground"], 0.0),
        ("dragon", ["fairy"], 0.0),
        ("normal", ["ghost"], 0.0),
        ("fire", ["water", "rock"], 0.25),
        ("electric", ["water", "flying"], 4.0),
        ("fire", ["grass", "water"], 1.0),
        ("ground", ["fire", "dark"], 2.0),
        ("psychic", ["normal", "psychic"], 0.5),
    ]

    for attack_type, defender_types, expected in cases:

        actual = type_effectiveness(
            attack_type,
            defender_types,
        )

        assert actual == expected, (
            f"{attack_type} against {defender_types}: "
            f"expected {expected}, got {actual}"
        )

        print(
            f"PASS: {attack_type} vs "
            f"{'/'.join(defender_types)} = {actual}x"
        )

    assert stab_multiplier(
        "fire", ["fire", "dark"]
    ) == 1.5

    assert stab_multiplier(
        "water", ["fire", "dark"]
    ) == 1.0

    matchup = offensive_matchup(
        attack_type="fighting",
        attacker_types=["water", "fighting"],
        defender_types=["dark", "ice"],
        base_power=120,
    )

    assert matchup["effective_power"] == 720.0

    profile = defensive_profile(
        ["dragon", "flying"]
    )

    assert profile["weaknesses"]["ice"] == 4.0
    assert "ground" in profile["immunities"]

    print("\nAll Pokemon strategy tests passed!")


if __name__ == "__main__":
    run_self_tests()
