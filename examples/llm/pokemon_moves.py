
"""Lightweight Generation 9 move metadata.

Covers 87 moves observed during tournament practice.

This is a metadata lookup, not a complete implementation
of Pokemon move mechanics.

Unknown moves return None rather than fabricated values.
"""

from __future__ import annotations

from examples.llm.pokemon_stats import normalize


# ============================================================
# MOVE DATABASE
# ============================================================

# Format:
# Name, Type, Category, Power, Accuracy, Priority, Target
#
# P = Physical
# S = Special
# T = Status
#
# N = Normal single target
# F = All adjacent foes
# A = All adjacent Pokemon
# SELF = User
# SIDE = User's side
# FIELD = Entire field
# ALLY = Adjacent ally
# ALL = All Pokemon


MOVE_ROWS = [
    ("Aqua Jet", "water", "P", 40, 100, 1, "N"),
    ("Hydro Pump", "water", "S", 110, 80, 0, "N"),
    ("Hurricane", "flying", "S", 110, 70, 0, "N"),
    ("Freeze-Dry", "ice", "S", 70, 100, 0, "N"),
    ("High Horsepower", "ground", "P", 95, 95, 0, "N"),
    ("Kowtow Cleave", "dark", "P", 85, True, 0, "N"),
    ("Tri Attack", "normal", "S", 80, 100, 0, "N"),
    ("Make It Rain", "steel", "S", 120, 100, 0, "F"),
    ("Low Kick", "fighting", "P", 0, 100, 0, "N"),
    ("Weather Ball", "normal", "S", 50, 100, 0, "N"),
    ("Ruination", "dark", "S", 0, 90, 0, "N"),
    ("Surging Strikes", "water", "P", 25, 100, 0, "N"),
    ("Spikes", "ground", "T", 0, True, 0, "FOE_SIDE"),
    ("Nasty Plot", "dark", "T", 0, True, 0, "SELF"),
    ("Wish", "normal", "T", 0, True, 0, "SELF"),
    ("Bleakwind Storm", "flying", "S", 100, 80, 0, "F"),
    ("Body Press", "fighting", "P", 80, 100, 0, "N"),
    ("Brave Bird", "flying", "P", 120, 100, 0, "N"),
    ("Bullet Punch", "steel", "P", 40, 100, 1, "N"),
    ("Calm Mind", "psychic", "T", 0, True, 0, "SELF"),
    ("Close Combat", "fighting", "P", 120, 100, 0, "N"),
    ("Dark Pulse", "dark", "S", 80, 100, 0, "N"),
    ("Dazzling Gleam", "fairy", "S", 80, 100, 0, "F"),
    ("Draco Meteor", "dragon", "S", 130, 90, 0, "N"),
    ("Drain Punch", "fighting", "P", 75, 100, 0, "N"),
    ("Earthquake", "ground", "P", 100, 100, 0, "A"),
    ("Encore", "normal", "T", 0, 100, 0, "N"),
    ("Eruption", "fire", "S", 150, 100, 0, "F"),
    ("Extreme Speed", "normal", "P", 80, 100, 2, "N"),
    ("Facade", "normal", "P", 70, 100, 0, "N"),
    ("Fake Out", "normal", "P", 40, 100, 3, "N"),
    ("Flare Blitz", "fire", "P", 120, 100, 0, "N"),
    ("Flash Cannon", "steel", "S", 80, 100, 0, "N"),
    ("Follow Me", "normal", "T", 0, True, 2, "SELF"),
    ("Foul Play", "dark", "P", 95, 100, 0, "N"),
    ("Giga Drain", "grass", "S", 75, 100, 0, "N"),
    ("Glaive Rush", "dragon", "P", 120, 100, 0, "N"),
    ("Grassy Glide", "grass", "P", 55, 100, 0, "N"),
    ("Haze", "ice", "T", 0, True, 0, "ALL"),
    ("Headlong Rush", "ground", "P", 120, 100, 0, "N"),
    ("Heat Wave", "fire", "S", 95, 90, 0, "F"),
    ("Helping Hand", "normal", "T", 0, True, 5, "ALLY"),
    ("Hyper Voice", "normal", "S", 90, 100, 0, "F"),
    ("Ice Beam", "ice", "S", 90, 100, 0, "N"),
    ("Ice Shard", "ice", "P", 40, 100, 1, "N"),
    ("Icicle Crash", "ice", "P", 85, 90, 0, "N"),
    ("Icicle Spear", "ice", "P", 25, 100, 0, "N"),
    ("Icy Wind", "ice", "S", 55, 95, 0, "F"),
    ("Iron Head", "steel", "P", 80, 100, 0, "N"),
    ("Knock Off", "dark", "P", 65, 100, 0, "N"),
    ("Leech Seed", "grass", "T", 0, 90, 0, "N"),
    ("Light Screen", "psychic", "T", 0, True, 0, "SIDE"),
    ("Liquidation", "water", "P", 85, 100, 0, "N"),
    ("Moonblast", "fairy", "S", 95, 100, 0, "N"),
    ("Mystical Fire", "fire", "S", 75, 100, 0, "N"),
    ("Overheat", "fire", "S", 130, 90, 0, "N"),
    ("Parting Shot", "dark", "T", 0, 100, 0, "N"),
    ("Poison Jab", "poison", "P", 80, 100, 0, "N"),
    ("Pollen Puff", "bug", "S", 90, 100, 0, "N"),
    ("Protect", "normal", "T", 0, True, 4, "SELF"),
    ("Psychic", "psychic", "S", 90, 100, 0, "N"),
    ("Rage Powder", "bug", "T", 0, True, 2, "SELF"),
    ("Recover", "normal", "T", 0, True, 0, "SELF"),
    ("Reflect", "psychic", "T", 0, True, 0, "SIDE"),
    ("Rock Slide", "rock", "P", 75, 90, 0, "F"),
    ("Sacred Sword", "fighting", "P", 90, 100, 0, "N"),
    ("Scald", "water", "S", 80, 100, 0, "N"),
    ("Scale Shot", "dragon", "P", 25, 90, 0, "N"),
    ("Shadow Ball", "ghost", "S", 80, 100, 0, "N"),
    ("Sludge Bomb", "poison", "S", 90, 100, 0, "N"),
    ("Snarl", "dark", "S", 55, 95, 0, "F"),
    ("Spirit Break", "fairy", "P", 75, 100, 0, "N"),
    ("Spore", "grass", "T", 0, 100, 0, "N"),
    ("Sucker Punch", "dark", "P", 70, 100, 1, "N"),
    ("Tailwind", "flying", "T", 0, True, 0, "SIDE"),
    ("Taunt", "dark", "T", 0, 100, 0, "N"),
    ("Thunder Wave", "electric", "T", 0, 90, 0, "N"),
    ("Thunderbolt", "electric", "S", 90, 100, 0, "N"),
    ("Toxic", "poison", "T", 0, 90, 0, "N"),
    ("Trick Room", "psychic", "T", 0, True, -7, "FIELD"),
    ("U-turn", "bug", "P", 70, 100, 0, "N"),
    ("Waterfall", "water", "P", 80, 100, 0, "N"),
    ("Wave Crash", "water", "P", 120, 100, 0, "N"),
    ("Wild Charge", "electric", "P", 90, 100, 0, "N"),
    ("Will-O-Wisp", "fire", "T", 0, 85, 0, "N"),
    ("Wood Hammer", "grass", "P", 120, 100, 0, "N"),
    ("Yawn", "normal", "T", 0, True, 0, "N"),
]


CATEGORY_NAMES = {
    "P": "PHYSICAL",
    "S": "SPECIAL",
    "T": "STATUS",
}

TARGET_NAMES = {
    "N": "NORMAL",
    "F": "ALL_ADJACENT_FOES",
    "A": "ALL_ADJACENT",
    "SELF": "SELF",
    "SIDE": "ALLY_SIDE",
    "FOE_SIDE": "FOE_SIDE",
    "FIELD": "FIELD",
    "ALLY": "ADJACENT_ALLY",
    "ALL": "ALL",
}


# ============================================================
# STRATEGIC MOVE CLASSIFICATION
# ============================================================

MOVE_TAGS = {
    "aquajet": ["priority"],

    "hydropump": ["high_power"],

    "hurricane": [
        "weather_dependent_accuracy",
        "possible_confusion",
    ],

    "freezedry": [
        "special_type_effectiveness",
        "possible_freeze",
    ],

    "highhorsepower": ["single_target_ground"],

    "kowtowcleave": ["always_hits"],

    "triattack": ["possible_status"],

    "makeitrain": [
        "spread_damage",
        "self_special_attack_reduction",
    ],

    "lowkick": ["weight_dependent_power"],

    "weatherball": [
        "weather_dependent_power",
        "weather_dependent_type",
    ],

    "ruination": ["fractional_hp_damage"],

    "surgingstrikes": [
        "multi_hit",
        "guaranteed_critical_hits",
    ],

    "spikes": ["entry_hazard"],

    "nastyplot": ["special_setup"],

    "wish": ["delayed_recovery"],

    "fakeout": [
        "first_turn_only",
        "flinch",
        "priority",
    ],

    "protect": [
        "protection",
        "consecutive_use_penalty",
    ],

    "suckerpunch": [
        "conditional_attack",
        "priority",
    ],

    "grassyglide": [
        "terrain_dependent_priority",
    ],

    "extremespeed": ["priority"],
    "bulletpunch": ["priority"],
    "iceshard": ["priority"],

    "tailwind": ["speed_control"],

    "trickroom": ["speed_control"],

    "icywind": ["speed_control"],

    "bleakwindstorm": [
        "possible_speed_reduction",
    ],

    "thunderwave": [
        "speed_control",
        "paralysis",
    ],

    "followme": ["redirection"],

    "ragepowder": [
        "redirection",
        "powder",
    ],

    "helpinghand": ["ally_damage_boost"],

    "reflect": ["physical_screen"],

    "lightscreen": ["special_screen"],

    "spore": [
        "sleep",
        "powder",
    ],

    "yawn": ["delayed_sleep"],

    "taunt": ["status_move_disruption"],

    "encore": ["move_lock"],

    "willowisp": [
        "burn",
        "physical_disruption",
    ],

    "toxic": ["bad_poison"],

    "leechseed": ["residual_damage"],

    "partingshot": [
        "attack_reduction",
        "special_attack_reduction",
        "pivot",
    ],

    "uturn": ["pivot"],

    "recover": ["recovery"],

    "calmmind": ["special_setup"],

    "haze": ["reset_stat_stages"],

    "eruption": ["hp_dependent_power"],

    "facade": ["status_dependent_power"],

    "knockoff": [
        "item_removal",
        "conditional_power",
    ],

    "bodypress": ["uses_defense"],

    "foulplay": ["uses_target_attack"],

    "sacredsword": [
        "ignores_defense_stages",
    ],

    "iciclespear": ["multi_hit"],

    "scaleshot": [
        "multi_hit",
        "self_speed_boost",
        "self_defense_reduction",
    ],

    "glaiverush": [
        "post_attack_vulnerability",
    ],

    "closecombat": [
        "self_defense_reduction",
        "self_special_defense_reduction",
    ],

    "headlongrush": [
        "self_defense_reduction",
        "self_special_defense_reduction",
    ],

    "dracometeor": [
        "self_special_attack_reduction",
    ],

    "overheat": [
        "self_special_attack_reduction",
    ],

    "snarl": ["special_attack_reduction"],

    "spiritbreak": [
        "special_attack_reduction",
    ],

    "mysticalfire": [
        "special_attack_reduction",
    ],

    "scald": ["possible_burn"],

    "rockslide": ["possible_flinch"],

    "iciclecrash": ["possible_flinch"],

    "ironhead": ["possible_flinch"],

    "waterfall": ["possible_flinch"],

    "darkpulse": ["possible_flinch"],

    "bravebird": ["recoil"],

    "flareblitz": ["recoil"],

    "wavecrash": ["recoil"],

    "wildcharge": ["recoil"],

    "woodhammer": ["recoil"],

    "drainpunch": ["draining_attack"],

    "gigadrain": ["draining_attack"],

    "pollenpuff": ["ally_healing"],
}


RECOIL_FRACTIONS = {
    "bravebird": 1 / 3,
    "flareblitz": 1 / 3,
    "wavecrash": 1 / 3,
    "wildcharge": 1 / 4,
    "woodhammer": 1 / 3,
}


# ============================================================
# BUILD LOOKUP TABLE
# ============================================================

MOVE_DATABASE = {}

for (
    name,
    move_type,
    category,
    power,
    accuracy,
    priority,
    target,
) in MOVE_ROWS:

    move_id = normalize(name)

    if move_id in MOVE_DATABASE:
        raise ValueError(
            f"Duplicate move: {move_id}"
        )

    MOVE_DATABASE[move_id] = {
        "id": move_id,
        "name": name,
        "type": move_type.upper(),
        "category": CATEGORY_NAMES[category],
        "base_power": power,

        "accuracy": (
            True
            if accuracy is True
            else accuracy / 100
        ),

        "priority": priority,

        "target": TARGET_NAMES[target],

        "tags": MOVE_TAGS.get(
            move_id, []
        ),

        "recoil_fraction": (
            RECOIL_FRACTIONS.get(
                move_id, 0.0
            )
        ),

        "source": "local_gen9_move_metadata",
    }


# ============================================================
# PUBLIC INTERFACE
# ============================================================

def get_move_metadata(move):

    if isinstance(move, dict):

        move_id = normalize(
            move.get("id")
            or move.get("name")
        )

    else:

        move_id = normalize(move)

    result = MOVE_DATABASE.get(move_id)

    if result is None:
        return None

    return {
        **result,
        "tags": list(result["tags"]),
    }


def get_pokemon_moves(pokemon, memory):

    """Combine observed draft and revealed battle moves.

    These are candidate moves, not necessarily currently
    legal or usable actions.
    """

    card = memory.get_card(
        pokemon.get("species")
    ) or {}

    move_ids = set()

    for move in card.get("moves") or []:

        move_ids.add(normalize(move))

    for move in pokemon.get("moves") or []:

        move_ids.add(normalize(move))

    move_ids.discard("")

    known = []

    unknown = []

    for move_id in sorted(move_ids):

        metadata = get_move_metadata(move_id)

        if metadata is None:

            unknown.append(move_id)

        else:

            known.append(metadata)

    return {
        "species": pokemon.get("species"),

        "candidate_moves": known,

        "unknown_moves": unknown,

        "revealed_moves": [
            normalize(move)

            for move in (
                pokemon.get("moves") or []
            )
        ],

        "draft_moves": [
            normalize(move)

            for move in (
                card.get("moves") or []
            )
        ],
    }


def effective_move_priority(
    pokemon,
    move,
    observation,
    ability=None,
):

    priority = move.get("priority", 0) or 0

    move_id = normalize(move.get("id"))

    category = normalize(
        move.get("category")
    )

    move_type = normalize(
        move.get("type")
    )

    ability = normalize(
        ability or pokemon.get("ability")
    )

    fields = {
        normalize(key)

        for key in (
            observation.get("fields") or {}
        )
    }

    if (
        ability == "prankster"
        and category == "status"
    ):

        priority += 1

    if (
        ability == "galewings"
        and move_type == "flying"
        and pokemon.get(
            "current_hp_fraction"
        ) == 1.0
    ):

        priority += 1

    if (
        move_id == "grassyglide"
        and "grassyterrain" in fields
    ):

        # The observed tournament user is Rillaboom,
        # normally grounded. Other users may require
        # additional grounding checks.
        types = {
            normalize(t)
            for t in pokemon.get("types") or []
        }

        grounded = (
            "gravity" in fields
            or normalize(pokemon.get("item"))
            == "ironball"
            or (
                "flying" not in types
                and ability != "levitate"
                and normalize(pokemon.get("item"))
                != "airballoon"
                and not pokemon.get(
                    "is_terastallized"
                )
            )
        )

        if grounded:

            priority = max(priority, 1)

    return priority
