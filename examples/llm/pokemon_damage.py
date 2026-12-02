
"""Approximate Pokemon damage distribution estimator.

Uses reconstructed draft stats and current battle observations.

Predictions are conditional estimates, not exact simulator
results. Hidden information and unsupported mechanics may
change actual damage.
"""

from __future__ import annotations

from math import floor
from statistics import mean

from examples.llm.pokemon_multihit import (
    SUPPORTED_MULTI_HIT_MOVES,
    hit_count_distribution,
    guaranteed_critical_hit,
    sequential_hit_distribution,
)

from examples.llm.pokemon_probability import (
    normalize_distribution,
    apply_accuracy,
    summarize_probability_distribution,
)

from examples.llm.pokemon_stats import (
    normalize,
    stage_multiplier,
    apply_stat_stages,
    estimate_hp,
)

from examples.analytical_agent import (
    effective_move_properties,
    ability_immunity,
    weather_multiplier,
    get_types,
    is_alive,
)

from examples.llm.pokemon_strategy import (
    type_effectiveness,
    stab_multiplier,
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_ROLLS = tuple(range(85, 101))

# These moves require additional mechanics that
# are not included in the initial estimator.
UNSUPPORTED_MOVES = {
    "bulletseed",
    "rockblast",
    "populationbomb",
    "doublehit",
    "dualwingbeat",
    "tripleaxel",
    "triplekick",
    "dragonenergy",
    "electroball",
    "gyroball",
    "lowkick",
    "grassknot",
    "heavyslam",
    "heatcrash",
    "nightshade",
    "seismictoss",
    "superfang",
    "endeavor",
    "finalgambit",
    "storedpower",
    "powertrip",
    "lastrespects",
    "ragefist",
    "terablast",
    "expandingforce",
    "psyshock",
    "psystrike",
    "secretsword",
    "fling",
    "beatup",
    "acrobatics",
    "hex",
    "venoshock",
    "brine",
    "avalanche",
    "revenge",
    "payback",
    "assurance",
    "retaliate",
    "stompingtantrum",
    "hardpress",
    "crushgrip",
    "wringout",
    "present",
    "magnitude",
    "fissure",
    "sheercold",
    "guillotine",
    "horndrill",
}

TYPE_BOOST_ITEMS = {
    "sharpbeak": "flying",
    "charcoal": "fire",
    "mysticwater": "water",
    "miracleseed": "grass",
    "magnet": "electric",
    "nevermeltice": "ice",
    "blackbelt": "fighting",
    "poisonbarb": "poison",
    "softsand": "ground",
    "twistedspoon": "psychic",
    "silverpowder": "bug",
    "hardstone": "rock",
    "spelltag": "ghost",
    "dragonfang": "dragon",
    "blackglasses": "dark",
    "metalcoat": "steel",
    "silkscarf": "normal",
    "fairyfeather": "fairy",
}

PROTECTION_ABILITIES = {
    "armortail",
    "queenlymajesty",
    "dazzling",
}


# ============================================================
# OBSERVATION HELPERS
# ============================================================

def get_field_names(observation):

    return {
        normalize(key)
        for key in (
            observation.get("fields") or {}
        )
    }


def get_weather_names(observation):

    return {
        normalize(key)
        for key in (
            observation.get("weather") or {}
        )
    }


def get_active_pokemon(observation):

    return [
        pokemon

        for pokemon in (
            (observation.get("active_pokemon") or [])
            +
            (observation.get(
                "opponent_active_pokemon"
            ) or [])
        )

        if is_alive(pokemon)
    ]


def resolve_item(pokemon, memory):

    current = pokemon.get("item")

    # Empty string means no currently held item.
    # Never restore a consumed Booster Energy,
    # Focus Sash, or other removed item.
    if current == "":
        return "", False

    item = normalize(current)

    if item not in {
        "",
        "unknownitem",
        "unknown",
        "none",
    }:

        return item, False

    card = memory.get_card(
        pokemon.get("species")
    )

    # Initial opponent item is an assumption when
    # the current item is still unrevealed.
    if card:

        return normalize(
            card.get("item")
        ), True

    return "", True


def resolve_ability(pokemon, memory):

    ability = normalize(
        pokemon.get("ability")
    )

    if ability and ability != "unknown":

        return ability, False

    card = memory.get_card(
        pokemon.get("species")
    )

    if card:

        return normalize(
            card.get("ability")
        ), True

    return "", True


def grounded(pokemon, observation):

    fields = get_field_names(observation)

    if "gravity" in fields:
        return True

    if pokemon.get("is_terastallized"):
        return None

    item = normalize(pokemon.get("item"))

    ability = normalize(
        pokemon.get("ability")
    )

    if item == "ironball":
        return True

    if item == "airballoon":
        return False

    if ability == "levitate":
        return False

    types = get_types(pokemon)

    if not types:
        return None

    return "flying" not in types


# ============================================================
# ACCURACY
# ============================================================

def accuracy_stage_multiplier(stage):

    stage = max(
        -6,
        min(6, int(stage or 0)),
    )

    if stage >= 0:
        return (3 + stage) / 3

    return 3 / (3 - stage)


def estimate_accuracy(
    attacker,
    defender,
    move,
    observation,
):

    accuracy = move.get("accuracy", 1.0)

    # Showdown may represent always-hit
    # moves using a boolean.
    if accuracy is True:
        return 1.0

    if not isinstance(
        accuracy,
        (int, float),
    ):

        accuracy = 1.0

    if accuracy > 1:

        accuracy /= 100

    weather = get_weather_names(observation)

    move_id = normalize(move.get("id"))

    if (
        move_id in {"thunder", "hurricane"}
        and weather & {"sunnyday", "desolateland"}
    ):

        accuracy = 0.5

    if move_id in {
        "thunder",
        "hurricane",
        "bleakwindstorm",
        "wildboltstorm",
        "sandsearstorm",
    } and "raindance" in weather:

        return 1.0

    if move_id == "blizzard" and weather & {
        "snow",
        "snowscape",
    }:

        return 1.0

    if (
        normalize(attacker.get("ability"))
        == "noguard"
        or normalize(defender.get("ability"))
        == "noguard"
    ):

        return 1.0

    attacker_accuracy = (
        attacker.get("boosts") or {}
    ).get("accuracy", 0)

    defender_evasion = (
        defender.get("boosts") or {}
    ).get("evasion", 0)

    accuracy *= accuracy_stage_multiplier(
        attacker_accuracy - defender_evasion
    )

    if normalize(attacker.get("ability")) == (
        "compoundeyes"
    ):

        accuracy *= 1.3

    if normalize(attacker.get("item")) == (
        "widelens"
    ):

        accuracy *= 1.1

    if normalize(attacker.get("ability")) == (
        "hustle"
    ) and normalize(
        move.get("category")
    ) == "physical":

        accuracy *= 0.8

    return max(0.0, min(1.0, accuracy))


# ============================================================
# DAMAGE DISTRIBUTION
# ============================================================

def damage_rolls(
    level,
    power,
    attack,
    defense,
    modifier=1.0,
):

    if modifier <= 0:
        return [0] * 16

    if power <= 0:
        return [0] * 16

    defense = max(1, defense)

    # Approximate integer rounding of the
    # standard Pokemon damage formula.
    base = (
        (
            (2 * level // 5 + 2)
            * power
            * attack
            / defense
        )
        // 50
    ) + 2

    return [
        max(
            1,
            floor(
                base
                * roll / 100
                * modifier
            ),
        )

        for roll in RANDOM_ROLLS
    ]


def summarize_distribution(
    rolls,
    accuracy,
    target_hp,
    target_max_hp,
):

    if not rolls:
        return None

    if target_hp <= 0:
        return None

    accuracy = max(
        0.0,
        min(1.0, accuracy),
    )

    expected_on_hit = mean(rolls)

    expected_damage = (
        expected_on_hit * accuracy
    )

    ko_given_hit = (
        sum(
            damage >= target_hp
            for damage in rolls
        )
        / len(rolls)
    )

    expected_useful = accuracy * mean(
        min(damage, target_hp)
        for damage in rolls
    )

    expected_excess = accuracy * mean(
        max(0, damage - target_hp)
        for damage in rolls
    )

    return {
        "damage_rolls": rolls,

        "minimum_damage": min(rolls),

        "maximum_damage": max(rolls),

        "mean_damage_on_hit": round(
            expected_on_hit, 2
        ),

        "accuracy": round(
            accuracy, 4
        ),

        "expected_damage": round(
            expected_damage, 2
        ),

        "minimum_hp_percent": round(
            100 * min(rolls) / target_max_hp,
            2,
        ),

        "maximum_hp_percent": round(
            100 * max(rolls) / target_max_hp,
            2,
        ),

        "ko_probability_given_hit": round(
            ko_given_hit, 4
        ),

        "estimated_ko_probability": round(
            ko_given_hit * accuracy,
            4,
        ),

        "expected_useful_damage": round(
            expected_useful, 2
        ),

        "expected_excess_damage": round(
            expected_excess, 2
        ),

        "target_current_hp": target_hp,

        "target_max_hp": target_max_hp,
    }


# ============================================================
# ATTACK DAMAGE ESTIMATION
# ============================================================


# ============================================================
# TEMPORARY DAMAGE DIAGNOSTICS
# ============================================================

from collections import Counter

_DAMAGE_FAILURE_COUNTS = Counter()


def _record_damage_failure(
    reason,
    attacker,
    defender,
    move,
):

    key = (
        reason,
        str(attacker.get("species")),
        str(defender.get("species")),
        str(move.get("id")),
    )

    _DAMAGE_FAILURE_COUNTS[key] += 1


def reset_damage_diagnostics():

    _DAMAGE_FAILURE_COUNTS.clear()


def get_damage_diagnostics():

    return [
        {
            "reason": reason,
            "attacker": attacker,
            "defender": defender,
            "move": move,
            "count": count,
        }

        for (
            reason,
            attacker,
            defender,
            move,
        ), count in
        _DAMAGE_FAILURE_COUNTS.most_common()
    ]



# ============================================================
# V7 STATIC DAMAGE MODIFIERS
# ============================================================

# Only apply Eviolite to species with confirmed eligibility.
# Expand this set when additional eligible cards are observed.
EVIOLITE_ELIGIBLE_SPECIES = {
    "porygon2",
}


def activated_damage_stat_multiplier(activation, stat):

    if not isinstance(activation, dict):
        return 1.0

    if normalize(activation.get("ability")) not in {
        "protosynthesis",
        "quarkdrive",
    }:
        return 1.0

    if activation.get("stat") != stat:
        return 1.0

    if stat in {"atk", "def", "spa", "spd"}:
        return 1.3

    return 1.0



def resolve_weather_ball(observation):

    weather = get_weather_names(observation)

    # Cloud Nine and Air Lock suppress weather effects.
    active = get_active_pokemon(observation)

    if any(
        normalize(pokemon.get("ability"))
        in {"cloudnine", "airlock"}

        for pokemon in active

        if pokemon and not pokemon.get("fainted")
    ):

        return "normal", 50

    if weather & {"sunnyday", "desolateland"}:

        return "fire", 100

    if weather & {"raindance", "primordialsea"}:

        return "water", 100

    if "sandstorm" in weather:

        return "rock", 100

    if weather & {"snow", "snowscape", "hail"}:

        return "ice", 100

    return "normal", 50



def fractional_hp_damage(target_hp, fraction=0.5):

    if target_hp <= 0:
        return 0

    return max(
        1,
        floor(target_hp * fraction),
    )



# ============================================================
# V7 MULTI-HIT INTEGRATION
# ============================================================

def summarize_weighted_damage(
    distribution,
    accuracy,
    target_hp,
    target_max_hp,
):

    conditional = normalize_distribution(
        distribution
    )

    unconditional = apply_accuracy(
        conditional,
        accuracy,
    )

    summary = summarize_probability_distribution(
        unconditional,
        target_hp,
    )

    on_hit = summarize_probability_distribution(
        conditional,
        target_hp,
    )

    return {
        # Compatibility field. These are unique outcomes,
        # NOT equally probable rolls.
        "damage_rolls": list(conditional),

        "damage_distribution_given_hit": conditional,

        "minimum_damage": min(conditional),

        "maximum_damage": max(conditional),

        "mean_damage_on_hit": (
            on_hit["expected_damage"]
        ),

        "accuracy": round(accuracy, 4),

        "expected_damage": (
            summary["expected_damage"]
        ),

        "minimum_hp_percent": round(
            100 * min(conditional) / target_max_hp,
            2,
        ),

        "maximum_hp_percent": round(
            100 * max(conditional) / target_max_hp,
            2,
        ),

        "ko_probability_given_hit": (
            on_hit["ko_probability"]
        ),

        "estimated_ko_probability": (
            summary["ko_probability"]
        ),

        "expected_useful_damage": (
            summary["expected_useful_damage"]
        ),

        "expected_excess_damage": (
            summary["expected_excess_damage"]
        ),

        "target_current_hp": target_hp,

        "target_max_hp": target_max_hp,

        "distribution_type": "weighted_multihit",
    }


def estimate_damage(
    attacker,
    defender,
    move,
    observation,
    memory,
    *,
    attacker_is_opponent=False,
    defender_is_opponent=True,
    spread=False,
):

    move_id = normalize(move.get("id"))

    category = normalize(
        move.get("category")
    )

    if category not in {
        "physical",
        "special",
    }:

        _record_damage_failure(
            'non_damaging_move',
            attacker,
            defender,
            move,
        )
        return None

    if move_id in UNSUPPORTED_MOVES:

        _record_damage_failure(
            'unsupported_move',
            attacker,
            defender,
            move,
        )
        return None

    # Do not fabricate Tera typing.
    if (
        attacker.get("is_terastallized")
        or defender.get("is_terastallized")
    ):

        _record_damage_failure(
            'terastallized_pokemon',
            attacker,
            defender,
            move,
        )
        return None

    attacker_stats = memory.get_stats(
        attacker
    )

    defender_stats = memory.get_stats(
        defender
    )

    if (
        attacker_stats is None
        or defender_stats is None
    ):

        _record_damage_failure(
            'missing_reconstructed_stats',
            attacker,
            defender,
            move,
        )
        return None

    attacker_card = memory.get_card(
        attacker.get("species")
    )

    if not attacker_card:
        _record_damage_failure(
            'missing_attacker_card',
            attacker,
            defender,
            move,
        )
        return None

    # Ensure our own reconstructed HP agrees
    # with actual observed maximum HP.
    for pokemon, stats, is_opponent in [
        (
            attacker,
            attacker_stats,
            attacker_is_opponent,
        ),
        (
            defender,
            defender_stats,
            defender_is_opponent,
        ),
    ]:

        if not is_opponent:

            observed_max = pokemon.get(
                "max_hp"
            )

            if (
                isinstance(observed_max, int)
                and observed_max > 0
                and observed_max != stats["hp"]
            ):

                _record_damage_failure(
                    'allied_hp_mismatch',
                    attacker,
                    defender,
                    move,
                )
                return None

    defender_hp = estimate_hp(
        defender,
        defender_stats,
        opponent=defender_is_opponent,
    )

    if (
        defender_hp is None
        or defender_hp["current_hp"] <= 0
    ):

        _record_damage_failure(
            'invalid_defender_hp',
            attacker,
            defender,
            move,
        )
        return None

    notes = []

    assumptions = [
        "No critical hit.",
        "Attacker successfully executes its move.",
        "Target remains on the field.",
        "No Protect or redirection.",
        "Approximate damage rounding.",
    ]

    attacker_item, uncertain_attacker_item = (
        resolve_item(attacker, memory)
    )

    defender_item, uncertain_defender_item = (
        resolve_item(defender, memory)
    )

    attacker_ability, uncertain_attacker_ability = (
        resolve_ability(attacker, memory)
    )

    defender_ability, uncertain_defender_ability = (
        resolve_ability(defender, memory)
    )

    if (
        uncertain_attacker_item
        or uncertain_defender_item
    ):

        assumptions.append(
            "Unrevealed items are estimated "
            "from observed draft cards."
        )

    if (
        uncertain_attacker_ability
        or uncertain_defender_ability
    ):

        assumptions.append(
            "Unrevealed abilities are estimated "
            "from observed draft cards."
        )

    if defender_is_opponent:

        assumptions.append(
            "Opponent current HP is estimated "
            "from its normalized HP fraction."
        )

    # Fill known initial ability/item information
    # without modifying the original observation.
    attacker = {
        **attacker,
        "ability": attacker_ability,
        "item": attacker_item,
    }

    defender = {
        **defender,
        "ability": defender_ability,
        "item": defender_item,
    }

    is_multi_hit = (
        move_id in SUPPORTED_MULTI_HIT_MOVES
    )

    critical_hit = guaranteed_critical_hit(
        move_id,
        defender_ability,
    )

    if critical_hit:

        assumptions.remove("No critical hit.")

        assumptions.append(
            "Guaranteed critical hits."
        )

        notes.append(
            "Critical hits ignore applicable stat "
            "stages and defensive screens."
        )

    attacker_boosts = dict(
        attacker.get("boosts") or {}
    )

    defender_boosts = dict(
        defender.get("boosts") or {}
    )

    if defender_ability == "unaware":

        for stat in ("atk", "spa", "def", "accuracy"):

            attacker_boosts[stat] = 0

        notes.append(
            "Defender Unaware ignores applicable "
            "attacker stat stages."
        )

    if attacker_ability == "unaware":

        for stat in ("def", "spd", "atk", "evasion"):

            defender_boosts[stat] = 0

        notes.append(
            "Attacker Unaware ignores applicable "
            "defender stat stages."
        )

    # Preserve the original defensive stage for
    # sequential Stamina calculations.
    original_defense_stage = (
        defender_boosts.get("def", 0)
    )

    if critical_hit:

        offensive_stat = (
            "atk" if category == "physical"
            else "spa"
        )

        defensive_stat = (
            "def" if category == "physical"
            else "spd"
        )

        attacker_boosts[offensive_stat] = max(
            0,
            attacker_boosts.get(
                offensive_stat, 0
            ),
        )

        defender_boosts[defensive_stat] = min(
            0,
            defender_boosts.get(
                defensive_stat, 0
            ),
        )

    attacker_adjusted = apply_stat_stages(
        attacker_stats,
        attacker_boosts,
    )

    defender_adjusted = apply_stat_stages(
        defender_stats,
        defender_boosts,
    )

    attacker = {
        **attacker,
        "boosts": attacker_boosts,
    }

    defender = {
        **defender,
        "boosts": defender_boosts,
    }

    attack_key = (
        "atk"
        if category == "physical"
        else "spa"
    )

    defense_key = (
        "def"
        if category == "physical"
        else "spd"
    )

    attack = attacker_adjusted[attack_key]

    defense = defender_adjusted[defense_key]

    move_type, power = (
        effective_move_properties(
            move,
            attacker,
        )
    )

    if move_id == "weatherball":

        weather_type, weather_power = (
            resolve_weather_ball(observation)
        )

        # With no effective weather, preserve existing
        # Normal-type conversion ability calculations.
        if weather_type != "normal":

            move_type = weather_type

            power = weather_power

        notes.append(
            f"Weather Ball: {move_type}, "
            f"{power} base power."
        )

    if power <= 0 and move_id != "ruination":
        _record_damage_failure(
            'nonpositive_move_power',
            attacker,
            defender,
            move,
        )
        return None

    # --------------------------------------------------------
    # SELECTED SPECIAL MOVE MECHANICS
    # --------------------------------------------------------

    if move_id == "bodypress":

        attack = attacker_adjusted["def"]

        notes.append(
            "Body Press uses Defense."
        )

    elif move_id == "foulplay":

        attack = defender_adjusted["atk"]

        notes.append(
            "Foul Play uses target Attack."
        )

    elif move_id == "sacredsword":

        defense = defender_stats["def"]

        notes.append(
            "Sacred Sword ignores Defense stages."
        )

    elif move_id == "knockoff":

        if defender_item:

            power *= 1.5

            notes.append(
                "Assuming held item is removable."
            )

    elif move_id == "facade":

        if normalize(
            attacker.get("status")
        ) in {
            "brn", "burn",
            "par", "paralysis",
            "psn", "tox",
            "poison",
        }:

            power *= 2

    # --------------------------------------------------------
    # ACTIVATED PARADOX STAT MODIFIERS
    # --------------------------------------------------------

    # Local import avoids a potential circular import.
    from examples.llm.pokemon_dynamic import (
        DynamicBattleState,
    )

    dynamic = DynamicBattleState(observation)

    attacker_activation = dynamic.get_activated_stat(
        attacker,
        attacker_is_opponent,
    )

    defender_activation = dynamic.get_activated_stat(
        defender,
        defender_is_opponent,
    )

    # Body Press uses the user's Defense.
    # Foul Play uses the target's Attack.
    if move_id == "bodypress":

        attack_activation = attacker_activation
        attack_stat = "def"

    elif move_id == "foulplay":

        attack_activation = defender_activation
        attack_stat = "atk"

    else:

        attack_activation = attacker_activation
        attack_stat = attack_key

    attack_multiplier = activated_damage_stat_multiplier(
        attack_activation,
        attack_stat,
    )

    defense_multiplier = activated_damage_stat_multiplier(
        defender_activation,
        defense_key,
    )

    if attack_multiplier != 1.0:

        attack = floor(
            attack * attack_multiplier
        )

        notes.append(
            "Activated Paradox offensive stat: x1.3"
        )

    if defense_multiplier != 1.0:

        defense = floor(
            defense * defense_multiplier
        )

        notes.append(
            "Activated Paradox defensive stat: x1.3"
        )

    # --------------------------------------------------------
    # TYPE EFFECTIVENESS AND STAB
    # --------------------------------------------------------

    try:

        effectiveness = type_effectiveness(
            move_type,
            get_types(defender),
        )

        stab = stab_multiplier(
            move_type,
            get_types(attacker),
        )

        if move_id == "freezedry":

            effectiveness = 1.0

            for target_type in get_types(
                defender
            ):

                effectiveness *= (
                    2.0
                    if target_type == "water"
                    else type_effectiveness(
                        "ice",
                        [target_type],
                    )
                )

    except ValueError:

        _record_damage_failure(
            'type_effectiveness_error',
            attacker,
            defender,
            move,
        )
        return None

    if ability_immunity(
        move_type,
        defender,
    ):

        effectiveness = 0.0

        notes.append(
            "Ability-based immunity."
        )

    if (
        defender_item == "airballoon"
        and move_type == "ground"
        and "gravity" not in
        get_field_names(observation)
    ):

        effectiveness = 0.0

    if (
        attacker_ability == "adaptability"
        and stab > 1
    ):

        stab = 2.0

    # --------------------------------------------------------
    # OFFENSIVE ITEMS AND ABILITIES
    # --------------------------------------------------------

    modifier = 1.0

    if (
        attacker_item == "choiceband"
        and category == "physical"
        and move_id not in {
            "bodypress",
            "foulplay",
        }
    ):

        attack = floor(attack * 1.5)

    if (
        attacker_item == "choicespecs"
        and category == "special"
    ):

        attack = floor(attack * 1.5)

    if attacker_item == "lifeorb":

        modifier *= 1.3

    if (
        attacker_item == "expertbelt"
        and effectiveness > 1
    ):

        modifier *= 1.2

    if (
        TYPE_BOOST_ITEMS.get(attacker_item)
        == move_type
    ):

        modifier *= 1.2

    if (
        attacker_ability in {
            "hugepower",
            "purepower",
        }
        and category == "physical"
        and move_id not in {
            "bodypress",
            "foulplay",
        }
    ):

        attack *= 2

    status = normalize(
        attacker.get("status")
    )

    if (
        attacker_ability == "guts"
        and status
        and category == "physical"
        and move_id not in {
            "bodypress",
            "foulplay",
        }
    ):

        attack = floor(attack * 1.5)

    elif (
        status in {"brn", "burn"}
        and category == "physical"
        and move_id != "facade"
        and attacker_ability != "guts"
    ):

        modifier *= 0.5

    if (
        attacker_ability == "hustle"
        and category == "physical"
        and move_id not in {
            "bodypress",
            "foulplay",
        }
    ):

        attack = floor(attack * 1.5)

    # --------------------------------------------------------
    # DEFENSIVE ITEMS AND ABILITIES
    # --------------------------------------------------------

    if (
        defender_item == "assaultvest"
        and defense_key == "spd"
    ):

        defense = floor(defense * 1.5)

    if defender_item == "eviolite":

        species = normalize(
            defender.get("species")
        )

        if species in EVIOLITE_ELIGIBLE_SPECIES:

            defense = floor(defense * 1.5)

            notes.append(
                "Eviolite defensive stat: x1.5"
            )

        else:

            assumptions.append(
                "Eviolite eligibility not confirmed."
            )

    if (
        defender_ability == "multiscale"
        and defender_hp["fraction"] >= 1.0
    ):

        modifier *= 0.5

    if (
        defender_ability in {
            "filter",
            "solidrock",
            "prismarmor",
        }
        and effectiveness > 1
    ):

        modifier *= 0.75

    if (
        defender_ability == "thickfat"
        and move_type in {"fire", "ice"}
    ):

        modifier *= 0.5

    if (
        defender_ability == "purifyingsalt"
        and move_type == "ghost"
    ):

        modifier *= 0.5

    # --------------------------------------------------------
    # RUIN ABILITIES
    # --------------------------------------------------------

    active = get_active_pokemon(
        observation
    )

    active_abilities = {
        resolve_ability(pokemon, memory)[0]
        for pokemon in active
    }

    if (
        "swordofruin" in active_abilities
        and defense_key == "def"
        and defender_ability != "swordofruin"
    ):

        defense = floor(defense * 0.75)

    if (
        "beadsofruin" in active_abilities
        and defense_key == "spd"
        and defender_ability != "beadsofruin"
    ):

        defense = floor(defense * 0.75)

    if (
        "tabletsofruin" in active_abilities
        and category == "physical"
        and attacker_ability != "tabletsofruin"
        and move_id not in {
            "bodypress",
            "foulplay",
        }
    ):

        attack = floor(attack * 0.75)

    if (
        "vesselofruin" in active_abilities
        and category == "special"
        and attacker_ability != "vesselofruin"
    ):

        attack = floor(attack * 0.75)

    # --------------------------------------------------------
    # WEATHER
    # --------------------------------------------------------

    modifier *= weather_multiplier(
        move_type,
        observation.get("weather"),
    )

    weather = get_weather_names(
        observation
    )

    if (
        "sandstorm" in weather
        and "rock" in get_types(defender)
        and defense_key == "spd"
    ):

        defense = floor(defense * 1.5)

    if (
        weather & {"snow", "snowscape"}
        and "ice" in get_types(defender)
        and defense_key == "def"
    ):

        defense = floor(defense * 1.5)

    # --------------------------------------------------------
    # TERRAIN
    # --------------------------------------------------------

    fields = get_field_names(
        observation
    )

    if grounded(attacker, observation):

        for terrain, boosted_type in {
            "grassyterrain": "grass",
            "electricterrain": "electric",
            "psychicterrain": "psychic",
        }.items():

            if (
                terrain in fields
                and move_type == boosted_type
            ):

                modifier *= 1.3

    if grounded(defender, observation):

        if (
            "grassyterrain" in fields
            and move_id in {
                "earthquake",
                "bulldoze",
            }
        ):

            modifier *= 0.5

        if (
            "mistyterrain" in fields
            and move_type == "dragon"
        ):

            modifier *= 0.5

    # --------------------------------------------------------
    # DEFENSIVE SCREENS
    # --------------------------------------------------------

    condition_key = (
        "opponent_side_conditions"
        if defender_is_opponent
        else "side_conditions"
    )

    conditions = {
        normalize(key)

        for key in (
            observation.get(condition_key)
            or {}
        )
    }

    has_screen = (
        "auroraveil" in conditions

        or (
            category == "physical"
            and "reflect" in conditions
        )

        or (
            category == "special"
            and "lightscreen" in conditions
        )
    )

    if (
        has_screen
        and attacker_ability != "infiltrator"
        and not critical_hit
    ):

        modifier *= (
            2 / 3
            if observation.get("is_doubles")
            else 0.5
        )

    # --------------------------------------------------------
    # PRIORITY BLOCKING
    # --------------------------------------------------------

    priority = move.get(
        "priority", 0
    ) or 0

    if (
        move_id == "grassyglide"
        and "grassyterrain" in fields
        and grounded(attacker, observation)
    ):

        priority = max(priority, 1)

    if (
        attacker_ability == "galewings"
        and move_type == "flying"
        and attacker.get(
            "current_hp_fraction"
        ) == 1.0
    ):

        priority += 1

    opposing_sides = (
        attacker_is_opponent
        != defender_is_opponent
    )

    if priority > 0 and opposing_sides:

        if (
            "psychicterrain" in fields
            and grounded(
                defender,
                observation,
            )
        ):

            effectiveness = 0.0

            notes.append(
                "Priority blocked by Psychic Terrain."
            )

        side_key = (
            "opponent_active_pokemon"
            if defender_is_opponent
            else "active_pokemon"
        )

        defender_side_abilities = {
            resolve_ability(pokemon, memory)[0]

            for pokemon in (
                observation.get(side_key) or []
            )

            if is_alive(pokemon)
        }

        if (
            defender_side_abilities
            & PROTECTION_ABILITIES
        ):

            effectiveness = 0.0

            notes.append(
                "Priority blocked by opposing ability."
            )

    # --------------------------------------------------------
    # DAMAGE ROLLS
    # --------------------------------------------------------

    if spread:

        modifier *= 0.75

    modifier *= effectiveness * stab

    if critical_hit:

        modifier *= 1.5

        if attacker_ability == "sniper":

            modifier *= 1.5

    accuracy = estimate_accuracy(
        attacker,
        defender,
        move,
        observation,
    )

    if move_id == "ruination":

        if effectiveness <= 0:

            damage = 0

        else:

            damage = fractional_hp_damage(
                defender_hp["current_hp"]
            )

        rolls = [damage] * 16

        notes.append(
            "Ruination deals half the target's "
            "current HP, independent of ordinary "
            "offensive and defensive modifiers."
        )

        assumptions.append(
            "Fractional damage depends on target HP "
            "at the moment of execution."
        )

    else:

        rolls = damage_rolls(
            level=attacker_card["level"],
            power=power,
            attack=attack,
            defense=defense,
            modifier=modifier,
        )

    weighted_distribution = None

    if is_multi_hit:

        hit_counts = hit_count_distribution(
            move_id,
            item=attacker_item,
            ability=attacker_ability,
        )

        initial_hp = defender_hp["current_hp"]
        maximum_hp = defender_hp["max_hp"]

        initial_multiscale = (
            defender_ability == "multiscale"
            and defender_hp["fraction"] >= 1.0
        )

        base_defense_stage = (
            defender_boosts.get("def", 0)
        )

        def rolls_for_state(hp, previous_hits):

            hit_modifier = modifier

            hit_defense = defense

            # Multiscale only applies while at full HP.
            if initial_multiscale and hp < maximum_hp:

                hit_modifier *= 2

            # Stamina increases Defense after each
            # successful damaging hit.
            if (
                defender_ability == "stamina"
                and category == "physical"
                and attacker_ability != "unaware"
            ):

                new_stage = min(
                    6,
                    original_defense_stage
                    + previous_hits,
                )

                if critical_hit:

                    new_stage = min(0, new_stage)

                old_multiplier = stage_multiplier(
                    base_defense_stage
                )

                new_multiplier = stage_multiplier(
                    new_stage
                )

                hit_defense = max(
                    1,

                    floor(
                        defense
                        * new_multiplier
                        / old_multiplier
                    ),
                )

            return damage_rolls(
                level=attacker_card["level"],
                power=power,
                attack=attack,
                defense=hit_defense,
                modifier=hit_modifier,
            )

        weighted_distribution = (
            sequential_hit_distribution(
                hit_counts=hit_counts,

                initial_hp=initial_hp,

                max_hp=maximum_hp,

                rolls_for_state=rolls_for_state,

                focus_sash=(
                    defender_item == "focussash"
                ),

                sturdy=(
                    defender_ability == "sturdy"
                ),
            )
        )

        notes.append(
            "Sequential multi-hit distribution."
        )

        notes.append(
            f"Hit-count probabilities: {hit_counts}"
        )

        if defender_ability == "stamina":

            notes.append(
                "Stamina updates Defense between hits."
            )

        if defender_ability == "multiscale":

            notes.append(
                "Multiscale evaluated per hit."
            )

        if (
            defender_item == "focussash"
            or defender_ability == "sturdy"
        ):

            notes.append(
                "Focus Sash or Sturdy evaluated "
                "between individual hits."
            )

        assumptions.append(
            "Multi-hit damage measures actual HP lost "
            "and stops when the target faints."
        )

        assumptions.append(
            "No contact-triggered attacker fainting "
            "or other unmodeled between-hit effects."
        )

    # Preserve pre-survival damage rolls for the
    # sequential simulator. Existing probability
    # summaries continue to use adjusted rolls.

    uncapped_damage_rolls = (
        list(rolls)
        if not is_multi_hit
        else None
    )

    # Focus Sash and Sturdy affect immediate
    # knockout probability at full health.
    if (
        not is_multi_hit
        and defender_hp["fraction"] >= 1.0
        and (
            defender_item == "focussash"
            or defender_ability == "sturdy"
        )
    ):

        rolls = [
            min(
                damage,
                max(
                    0,
                    defender_hp["current_hp"] - 1,
                ),
            )

            for damage in rolls
        ]

        notes.append(
            "Full-health Focus Sash or Sturdy "
            "may prevent a single-hit knockout."
        )

    if weighted_distribution is not None:

        result = summarize_weighted_damage(
            weighted_distribution,
            accuracy,
            defender_hp["current_hp"],
            defender_hp["max_hp"],
        )

    else:

        result = summarize_distribution(
            rolls,
            accuracy,
            defender_hp["current_hp"],
            defender_hp["max_hp"],
        )

    if result is None:
        _record_damage_failure(
            'invalid_damage_distribution',
            attacker,
            defender,
            move,
        )
        return None

    result.update({
        "uncapped_damage_rolls": uncapped_damage_rolls,
        "attacker": attacker.get("species"),

        "defender": defender.get("species"),

        "move": move_id,

        "category": category,

        "move_type": move_type,

        "effective_power": power,

        "effective_attack": attack,

        "effective_defense": defense,

        "type_effectiveness": effectiveness,

        "stab": stab,

        "priority": priority,

        "spread": spread,

        "attacker_item": attacker_item,

        "defender_item": defender_item,

        "modifier": round(modifier, 4),

        "assumptions": assumptions,

        "notes": notes,

        "confidence": (
            "approximate"
        ),
    })

    return result


# ============================================================
# ANALYZE AVAILABLE ALLIED ATTACKS
# ============================================================

def analyze_damage_options(
    observation,
    memory,
):

    allies = observation.get(
        "active_pokemon"
    ) or []

    opponents = observation.get(
        "opponent_active_pokemon"
    ) or []

    available_moves = observation.get(
        "available_moves"
    ) or []

    results = []

    for slot, attacker in enumerate(allies):

        if not is_alive(attacker):
            continue

        if slot >= len(available_moves):
            continue

        for move in available_moves[slot] or []:

            target_type = str(
                move.get("target", "")
            ).upper()

            spread_move = target_type in {
                "ALL_ADJACENT",
                "ALL_ADJACENT_FOES",
            }

            if spread_move:

                targets = [
                    pokemon
                    for pokemon in opponents
                    if is_alive(pokemon)
                ]

                affected_count = len(targets)

                if target_type == "ALL_ADJACENT":

                    affected_count += sum(
                        index != slot
                        and is_alive(pokemon)

                        for index, pokemon
                        in enumerate(allies)
                    )

                spread = affected_count > 1

            else:

                legal_species = {
                    normalize(
                        target.get("species")
                    )

                    for target in (
                        move.get("target_options")
                        or []
                    )

                    if target.get("side")
                    == "opponent"
                }

                targets = [
                    pokemon

                    for pokemon in opponents

                    if is_alive(pokemon)
                    and normalize(
                        pokemon.get("species")
                    ) in legal_species
                ]

                spread = False

            for defender in targets:

                result = estimate_damage(
                    attacker,
                    defender,
                    move,
                    observation,
                    memory,
                    spread=spread,
                )

                if result is None:
                    continue

                result["slot"] = slot

                results.append(result)

    return results
