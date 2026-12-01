
"""Advanced competitive Pokemon VGC agent.

Extends OptimizedAgent with:
- Special move mechanics
- Terrain and priority awareness
- Incoming threat estimation
- Recoil awareness
- Joint action scoring
- Numerical lineup and lead-pair ranking
- Safe duplicate-switch correction
- Remaining clock awareness

Gemini retains responsibility for final strategic decisions.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product

from dotenv import load_dotenv

from examples.optimized_agent import (
    OptimizedAgent,
    analyze_battle_memory,
)

from examples.analytical_agent import (
    normalize,
    get_types,
    is_alive,
    estimate_attack,
    stat_modifier,
    repair_missing_targets,
)

from examples.llm.pokemon_strategy import (
    type_effectiveness,
    POKEMON_TYPES,
)

from examples.llm.providers import provider_from_env


# ============================================================
# CONFIGURATION
# ============================================================

TOP_JOINT_ACTIONS = 8
TOP_LINEUPS = 5
TOP_LEAD_PAIRS = 5

RECOIL_MOVES = {
    "wildcharge": 0.25,
    "flareblitz": 1 / 3,
    "wavecrash": 1 / 3,
    "woodhammer": 1 / 3,
    "doubleedge": 1 / 3,
    "bravebird": 1 / 3,
    "headsmash": 0.5,
}

PRIORITY_BLOCKING_ABILITIES = {
    "armortail",
    "queenlymajesty",
    "dazzling",
}

PROTECT_MOVES = {
    "protect",
    "detect",
    "spikyshield",
    "kingsshield",
    "banefulbunker",
    "obstruct",
    "silktrap",
    "burningbulwark",
}

SUPPORT_VALUES = {
    "tailwind": 30,
    "trickroom": 30,
    "fakeout": 30,
    "spore": 35,
    "ragepowder": 20,
    "followme": 20,
    "helpinghand": 15,
    "taunt": 20,
    "encore": 20,
    "thunderwave": 20,
    "reflect": 18,
    "lightscreen": 18,
    "partingshot": 22,
    "recover": 18,
    "roost": 18,
    "protect": 10,
    "detect": 10,
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def hp_fraction(pokemon):

    value = pokemon.get(
        "current_hp_fraction"
    )

    if not isinstance(value, (int, float)):
        return 1.0

    return max(0.0, min(1.0, value))


def species(pokemon):

    return pokemon.get(
        "species", "unknown"
    )


def find_pokemon(pokemon_list, name):

    name = normalize(name)

    return next(
        (
            p for p in pokemon_list
            if isinstance(p, dict)
            and normalize(p.get("species")) == name
        ),
        None,
    )


def known_effectiveness(move_type, defender):

    types = get_types(defender)

    if not types:
        return None

    if defender.get("is_terastallized"):
        return None

    try:
        return type_effectiveness(
            move_type,
            types,
        )

    except ValueError:
        return None


def adjusted_stat(pokemon, stat):

    base = (
        pokemon.get("base_stats") or {}
    ).get(stat)

    if not base:
        return None

    return (
        base * stat_modifier(pokemon, stat)
    )


# ============================================================
# TERRAIN ANALYSIS
# ============================================================

def get_terrain(observation):

    fields = {
        normalize(key)
        for key in (
            observation.get("fields") or {}
        )
    }

    for terrain in (
        "psychicterrain",
        "grassyterrain",
        "electricterrain",
        "mistyterrain",
    ):

        if terrain in fields:
            return terrain

    return None


def grounded(pokemon, observation):

    fields = {
        normalize(key)
        for key in (
            observation.get("fields") or {}
        )
    }

    if "gravity" in fields:
        return True

    ability = normalize(
        pokemon.get("ability")
    )

    item = normalize(
        pokemon.get("item")
    )

    if item == "ironball":
        return True

    if item == "airballoon":
        return False

    if ability == "levitate":
        return False

    if pokemon.get("is_terastallized"):
        return None

    types = get_types(pokemon)

    if not types:
        return None

    return "flying" not in types


def effective_priority(
    attacker,
    move,
    observation,
):

    priority = move.get("priority", 0) or 0

    move_id = normalize(move.get("id"))

    ability = normalize(
        attacker.get("ability")
    )

    category = normalize(
        move.get("category")
    )

    terrain = get_terrain(observation)

    if (
        move_id == "grassyglide"
        and terrain == "grassyterrain"
        and grounded(attacker, observation)
    ):
        priority = max(priority, 1)

    if (
        ability == "prankster"
        and category == "status"
    ):
        priority += 1

    return priority


def priority_block_reason(
    attacker,
    defender,
    move,
    observation,
):

    priority = effective_priority(
        attacker,
        move,
        observation,
    )

    if priority <= 0:
        return None

    terrain = get_terrain(observation)

    if (
        terrain == "psychicterrain"
        and grounded(defender, observation)
        is True
    ):
        return (
            "Psychic Terrain may block this "
            "priority attack against a grounded target."
        )

    opponents = (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    )

    for pokemon in opponents:

        if not is_alive(pokemon):
            continue

        ability = normalize(
            pokemon.get("ability")
        )

        if ability in PRIORITY_BLOCKING_ABILITIES:

            return (
                f"{species(pokemon)} has "
                f"{ability}, which blocks opposing "
                "priority moves targeting its side."
            )

    return None


# ============================================================
# SPECIAL MOVE MECHANICS
# ============================================================

def advanced_attack_score(
    attacker,
    defender,
    move,
    observation,
    spread=False,
    friendly=False,
):

    result = estimate_attack(
        attacker,
        defender,
        move,
        observation,
        spread=spread,
    )

    if result is None:
        return None

    result = dict(result)

    move_id = normalize(move.get("id"))

    move_type = result["move_type"]

    category = normalize(
        move.get("category")
    )

    notes = []

    # ----------------------------------------
    # Body Press
    # ----------------------------------------

    if move_id == "bodypress":

        attack = adjusted_stat(
            attacker, "def"
        )

        defense = adjusted_stat(
            defender, "def"
        )

        if attack and defense:

            result["stat_ratio"] = (
                attack / defense
            )

            notes.append(
                "Body Press uses the attacker's Defense."
            )

    # ----------------------------------------
    # Foul Play
    # ----------------------------------------

    elif move_id == "foulplay":

        attack = adjusted_stat(
            defender, "atk"
        )

        defense = adjusted_stat(
            defender, "def"
        )

        if attack and defense:

            result["stat_ratio"] = (
                attack / defense
            )

            notes.append(
                "Foul Play uses the target's Attack."
            )

    # ----------------------------------------
    # Sacred Sword
    # ----------------------------------------

    elif move_id == "sacredsword":

        attack = adjusted_stat(
            attacker, "atk"
        )

        defense = (
            defender.get("base_stats") or {}
        ).get("def")

        if attack and defense:

            result["stat_ratio"] = (
                attack / defense
            )

            notes.append(
                "Sacred Sword ignores target "
                "Defense stat stages."
            )

    # ----------------------------------------
    # Freeze-Dry
    # ----------------------------------------

    elif move_id == "freezedry":

        multiplier = 1.0

        for defender_type in get_types(defender):

            if defender_type == "water":

                multiplier *= 2.0

            else:

                multiplier *= type_effectiveness(
                    "ice",
                    defender_type,
                )

        result["type_effectiveness"] = multiplier

        notes.append(
            "Freeze-Dry is super effective against Water."
        )

    # ----------------------------------------
    # Knock Off
    # ----------------------------------------

    elif move_id == "knockoff":

        item = normalize(
            defender.get("item")
        )

        if item and item not in {
            "unknownitem",
            "none",
            "noitem",
        }:

            result["base_power"] *= 1.5

            notes.append(
                "Knock Off may receive a power bonus "
                "against a removable held item."
            )

    # ----------------------------------------
    # Terrain modifiers
    # ----------------------------------------

    terrain = get_terrain(observation)

    terrain_modifier = 1.0

    if grounded(attacker, observation):

        boosted_types = {
            "grassyterrain": "grass",
            "electricterrain": "electric",
            "psychicterrain": "psychic",
        }

        if boosted_types.get(terrain) == move_type:

            terrain_modifier *= 1.3

    if (
        terrain == "grassyterrain"
        and move_id in {
            "earthquake",
            "bulldoze",
            "magnitude",
        }
        and grounded(defender, observation)
    ):

        terrain_modifier *= 0.5

        notes.append(
            "Grassy Terrain weakens this Ground attack."
        )

    if (
        terrain == "mistyterrain"
        and move_type == "dragon"
        and grounded(defender, observation)
    ):

        terrain_modifier *= 0.5

    # ----------------------------------------
    # Selected ability and item modifiers
    # ----------------------------------------

    attacker_ability = normalize(
        attacker.get("ability")
    )

    defender_ability = normalize(
        defender.get("ability")
    )

    attacker_item = normalize(
        attacker.get("item")
    )

    defender_item = normalize(
        defender.get("item")
    )

    additional_modifier = 1.0

    if (
        attacker_ability == "adaptability"
        and result["stab"] > 1
    ):

        result["stab"] = 2.0

    if (
        attacker_item == "choiceband"
        and category == "physical"
    ):

        additional_modifier *= 1.5

    if (
        attacker_item == "choicespecs"
        and category == "special"
    ):

        additional_modifier *= 1.5

    if attacker_item == "lifeorb":

        additional_modifier *= 1.3

        notes.append(
            "Life Orb increases damage but causes recoil."
        )

    if (
        defender_item == "assaultvest"
        and category == "special"
    ):

        additional_modifier /= 1.5

    if (
        defender_ability == "multiscale"
        and hp_fraction(defender) >= 1
    ):

        additional_modifier *= 0.5

    if (
        defender_ability in {
            "filter",
            "solidrock",
            "prismarmor",
        }
        and result["type_effectiveness"] > 1
    ):

        additional_modifier *= 0.75

    # ----------------------------------------
    # Recalculate the offensive score
    # ----------------------------------------

    score = (
        result["base_power"]
        * result["type_effectiveness"]
        * result["stab"]
        * result["weather_modifier"]
        * result["stat_ratio"]
        * result["accuracy"]
        * result["spread_modifier"]
        * result["burn_modifier"]
        * terrain_modifier
        * additional_modifier
    )

    blocked = None

    if not friendly:

        blocked = priority_block_reason(
            attacker,
            defender,
            move,
            observation,
        )

        if blocked:
            score = 0.0
            notes.append(blocked)

    # ----------------------------------------
    # Recoil awareness
    # ----------------------------------------

    recoil = RECOIL_MOVES.get(
        move_id, 0.0
    )

    if attacker_ability == "rockhead":
        recoil = 0.0

    recoil_penalty = 0.0

    if recoil:

        recoil_penalty = (
            score
            * recoil
            * (2 - hp_fraction(attacker))
        )

        notes.append(
            "Recoil damage may threaten the attacker, "
            "especially at low remaining HP."
        )

    result.update({
        "offensive_score": round(score, 2),

        "terrain_modifier": terrain_modifier,

        "additional_modifier": round(
            additional_modifier, 3
        ),

        "effective_priority": effective_priority(
            attacker,
            move,
            observation,
        ),

        "priority_block_warning": blocked,

        "recoil_fraction_of_damage": round(
            recoil, 3
        ),

        "recoil_penalty": round(
            recoil_penalty, 2
        ),

        "adjusted_score": round(
            score - recoil_penalty, 2
        ),

        "mechanical_notes": notes,
    })

    return result


# ============================================================
# INCOMING THREAT ESTIMATION
# ============================================================

def potential_threat(
    attacker,
    defender,
):

    """Estimate potential STAB threat.

    Does not assume the opponent actually has
    every move matching its Pokemon types.
    """

    attacker_types = get_types(attacker)

    if not attacker_types:
        return 0.0

    stats = attacker.get(
        "base_stats"
    ) or {}

    defender_stats = defender.get(
        "base_stats"
    ) or {}

    attack = max(
        adjusted_stat(attacker, "atk") or 1,
        adjusted_stat(attacker, "spa") or 1,
    )

    defense = min(
        adjusted_stat(defender, "def") or 1,
        adjusted_stat(defender, "spd") or 1,
    )

    if not stats or not defender_stats:
        return 0.0

    multipliers = [
        known_effectiveness(t, defender)
        for t in attacker_types
    ]

    multipliers = [
        m for m in multipliers
        if m is not None
    ]

    if not multipliers:
        return 0.0

    hp = max(
        0.25,
        hp_fraction(defender),
    )

    return round(
        max(multipliers)
        * attack
        / max(defense, 1)
        / hp,
        3,
    )


def analyze_incoming_threats(observation):

    allies = [
        p for p in (
            observation.get("active_pokemon") or []
        )
        if is_alive(p)
    ]

    opponents = [
        p for p in (
            observation.get(
                "opponent_active_pokemon"
            ) or []
        )
        if is_alive(p)
    ]

    threats = []

    for enemy in opponents:

        for ally in allies:

            score = potential_threat(
                enemy,
                ally,
            )

            threats.append({
                "opponent": species(enemy),

                "threatened_ally": species(ally),

                "potential_stab_threat": score,

                "known_opponent_moves": (
                    enemy.get("moves") or []
                ),

                "ally_hp_fraction": hp_fraction(
                    ally
                ),

                "opponent_hp_fraction": hp_fraction(
                    enemy
                ),
            })

    threats.sort(
        key=lambda entry: (
            entry["potential_stab_threat"]
        ),
        reverse=True,
    )

    return threats


# ============================================================
# TEAM PREVIEW AND LINEUP OPTIMIZATION
# ============================================================

def preview_threat(attacker, defender):

    """Potential type matchup at full health."""

    attacker = {
        **attacker,
        "current_hp_fraction": 1.0,
    }

    defender = {
        **defender,
        "current_hp_fraction": 1.0,
    }

    return potential_threat(
        attacker,
        defender,
    )


def lineup_score(team, opponents):

    if not team or not opponents:
        return 0.0

    offensive_coverage = sum(
        max(
            preview_threat(p, enemy)
            for p in team
        )
        for enemy in opponents
    ) / len(opponents)

    incoming_risk = sum(
        max(
            preview_threat(enemy, p)
            for enemy in opponents
        )
        for p in team
    ) / len(team)

    weaknesses = 0

    for attack_type in POKEMON_TYPES:

        multipliers = [
            known_effectiveness(
                attack_type,
                p,
            )
            for p in team
        ]

        known = [
            m for m in multipliers
            if m is not None
        ]

        weak_count = sum(
            m > 1 for m in known
        )

        covered = any(
            m < 1 for m in known
        )

        if weak_count >= 2:

            weaknesses += (
                weak_count - 1
            ) * (0.5 if covered else 1.0)

    moves = {
        normalize(move)
        for p in team
        for move in (
            p.get("moves") or []
        )
    }

    speed_control = len(
        moves & {
            "tailwind",
            "trickroom",
            "icywind",
            "electroweb",
            "thunderwave",
        }
    )

    support = len(
        moves & {
            "fakeout",
            "taunt",
            "spore",
            "ragepowder",
            "followme",
            "partingshot",
        }
    )

    return round(
        2.0 * offensive_coverage
        - 0.7 * incoming_risk
        - 0.5 * weaknesses
        + 0.6 * min(speed_control, 2)
        + 0.25 * min(support, 4),
        3,
    )


def lead_pair_score(pair, opponents):

    if not opponents:
        return 0.0

    score = lineup_score(
        pair,
        opponents,
    )

    # Penalize common attacks that threaten
    # both leading Pokemon.
    for attack_type in POKEMON_TYPES:

        multipliers = [
            known_effectiveness(
                attack_type,
                p,
            )
            for p in pair
        ]

        if all(
            m is not None and m > 1
            for m in multipliers
        ):

            score -= 0.6

    moves = {
        normalize(move)
        for p in pair
        for move in (
            p.get("moves") or []
        )
    }

    if (
        "fakeout" in moves
        and moves & {
            "tailwind",
            "trickroom",
        }
    ):

        score += 1.0

    if (
        "followme" in moves
        or "ragepowder" in moves
    ):

        score += 0.5

    return round(score, 3)


def rank_lineups(observation):

    roster = [
        p for p in (
            observation.get("your_roster") or []
        )
        if isinstance(p, dict)
    ]

    opponents = [
        p for p in (
            observation.get("opponent_roster") or []
        )
        if isinstance(p, dict)
    ]

    ranked = []

    for team in combinations(roster, 4):

        lead_pairs = []

        for pair in combinations(team, 2):

            lead_pairs.append({
                "leads": [
                    species(p)
                    for p in pair
                ],

                "score": lead_pair_score(
                    pair,
                    opponents,
                ),
            })

        lead_pairs.sort(
            key=lambda entry: entry["score"],
            reverse=True,
        )

        ranked.append({
            "bring": [
                species(p)
                for p in team
            ],

            "lineup_score": lineup_score(
                team,
                opponents,
            ),

            "suggested_leads": (
                lead_pairs[:TOP_LEAD_PAIRS]
            ),
        })

    ranked.sort(
        key=lambda entry: entry["lineup_score"],
        reverse=True,
    )

    return {
        "lineups_evaluated": len(ranked),

        "top_lineups": ranked[:TOP_LINEUPS],

        "note": (
            "Lineup rankings use potential STAB "
            "coverage, defensive matchups, speed "
            "control and support. They are heuristic "
            "recommendations, not predicted win rates. "
            "Use actual moves and opponent strategy "
            "when choosing the final lineup."
        ),
    }


# ============================================================
# INDIVIDUAL ACTION SCORING
# ============================================================

def score_slot_options(
    state,
    observation,
    battle_memory,
):

    if not state.legal_actions:
        return []

    template = state.legal_actions[0].input.get(
        "action"
    ) or {}

    if template.get("type") != "doubles_turn":
        return []

    slots = sorted(
        template.get("slots") or [],
        key=lambda slot: slot.get("slot", 0),
    )

    allies = (
        observation.get("active_pokemon") or []
    )

    opponents = (
        observation.get(
            "opponent_active_pokemon"
        ) or []
    )

    moves_by_slot = (
        observation.get("available_moves") or []
    )

    team = list(
        (
            observation.get("team") or {}
        ).values()
    )

    live_enemies = [
        p for p in opponents
        if is_alive(p)
    ]

    warnings = {
        (
            warning.get("slot"),
            normalize(warning.get("move")),
        ): warning
        for warning in (
            battle_memory.get("move_warnings")
            or []
        )
    }

    scored_slots = []

    for slot_number, slot in enumerate(slots):

        attacker = (
            allies[slot_number]
            if slot_number < len(allies)
            else None
        )

        ally = next(
            (
                p for index, p in enumerate(allies)
                if index != slot_number
                and is_alive(p)
            ),
            None,
        )

        known_moves = (
            moves_by_slot[slot_number]
            if slot_number < len(moves_by_slot)
            else []
        ) or []

        move_lookup = {
            normalize(m.get("id")): m
            for m in known_moves
            if isinstance(m, dict)
        }

        candidates = []

        for option_index, option in enumerate(
            slot.get("options") or []
        ):

            action_type = option.get("type")

            # --------------------------------
            # Pass
            # --------------------------------

            if action_type == "pass":

                candidates.append({
                    "option": option_index,
                    "target": None,
                    "type": "pass",
                    "score": 0.0,
                })

                continue

            # --------------------------------
            # Switch
            # --------------------------------

            if action_type == "switch":

                replacement = find_pokemon(
                    team,
                    option.get("species"),
                )

                score = 5.0

                if replacement and live_enemies:

                    incoming = max(
                        potential_threat(
                            enemy,
                            replacement,
                        )
                        for enemy in live_enemies
                    )

                    outgoing = max(
                        potential_threat(
                            replacement,
                            enemy,
                        )
                        for enemy in live_enemies
                    )

                    score = (
                        15
                        + 8 * outgoing
                        - 10 * incoming
                    )

                candidates.append({
                    "option": option_index,
                    "target": None,
                    "type": "switch",
                    "species": option.get("species"),
                    "score": round(score, 2),
                })

                continue

            # --------------------------------
            # Moves
            # --------------------------------

            if (
                action_type != "move"
                or not is_alive(attacker)
            ):
                continue

            move_id = normalize(
                option.get("move_id")
            )

            move = move_lookup.get(move_id)

            if move is None:
                continue

            targets = option.get("targets") or [None]

            for target_id in targets:

                entry = {
                    "option": option_index,

                    "target": target_id,

                    "type": "move",

                    "move_id": move_id,

                    "opponent_effects": [],

                    "friendly_fire_score": 0.0,

                    "score": 0.0,

                    "notes": [],
                }

                category = normalize(
                    move.get("category")
                )

                targeting = str(
                    move.get("target", "")
                ).upper()

                # Identify target species.
                target_option = next(
                    (
                        t for t in (
                            move.get("target_options")
                            or []
                        )
                        if t.get("target") == target_id
                    ),
                    {},
                )

                target_side = target_option.get(
                    "side"
                )

                target_species = target_option.get(
                    "species"
                )

                enemy = find_pokemon(
                    live_enemies,
                    target_species,
                )

                # Avoid damaging targeted allies.
                if (
                    category != "status"
                    and target_side in {"ally", "self"}
                    and move_id != "pollenpuff"
                ):

                    entry["score"] = -100.0

                    entry["notes"].append(
                        "Direct damaging attack "
                        "against own side."
                    )

                    candidates.append(entry)
                    continue

                # Support move scoring.
                if category == "status":

                    entry["score"] = (
                        SUPPORT_VALUES.get(
                            move_id, 8
                        )
                    )

                else:

                    spread_foes = (
                        targeting
                        == "ALL_ADJACENT_FOES"
                    )

                    spread_all = (
                        targeting
                        == "ALL_ADJACENT"
                    )

                    if spread_foes or spread_all:

                        affected = list(live_enemies)

                        if spread_all and ally:
                            affected.append(ally)

                        spread = len(affected) > 1

                        for defender in live_enemies:

                            result = advanced_attack_score(
                                attacker,
                                defender,
                                move,
                                observation,
                                spread=spread,
                            )

                            if result:

                                entry[
                                    "opponent_effects"
                                ].append(result)

                        if spread_all and ally:

                            result = advanced_attack_score(
                                attacker,
                                ally,
                                move,
                                observation,
                                spread=spread,
                                friendly=True,
                            )

                            if result:

                                entry[
                                    "friendly_fire_score"
                                ] = result[
                                    "offensive_score"
                                ]

                    elif enemy:

                        result = advanced_attack_score(
                            attacker,
                            enemy,
                            move,
                            observation,
                        )

                        if result:

                            entry[
                                "opponent_effects"
                            ].append(result)

                    for result in entry[
                        "opponent_effects"
                    ]:

                        # A modest preference for
                        # pressuring weakened opponents.
                        remaining = result.get(
                            "target_hp_fraction"
                        )

                        if remaining is None:
                            remaining = 1.0

                        hp_weight = (
                            1.0
                            + 0.35 * (1 - remaining)
                        )

                        entry["score"] += (
                            result["adjusted_score"]
                            * hp_weight
                        )

                    if move_id == "fakeout":

                        entry["score"] += (
                            SUPPORT_VALUES["fakeout"]
                        )

                # ----------------------------
                # Memory-based warnings
                # ----------------------------

                warning = warnings.get(
                    (slot_number, move_id)
                )

                if warning:

                    entry["notes"].append(
                        warning.get("warning")
                    )

                    if move_id in {
                        "fakeout",
                        "firstimpression",
                    }:

                        entry["score"] = -100.0

                    elif move_id in PROTECT_MOVES:

                        probability = warning.get(
                            "approx_success_probability",
                            0.33,
                        )

                        entry["score"] *= probability

                # ----------------------------
                # Speed-control duplication
                # ----------------------------

                speed_control = battle_memory.get(
                    "speed_control"
                ) or {}

                trick_room = (
                    speed_control.get(
                        "trick_room"
                    ) or {}
                ).get("active", False)

                own_tailwind = (
                    speed_control.get(
                        "own_tailwind"
                    ) or {}
                ).get("active", False)

                if move_id == "tailwind":

                    if own_tailwind:

                        entry["score"] = -50.0

                        entry["notes"].append(
                            "Tailwind is already active."
                        )

                    elif trick_room:

                        entry["score"] -= 25.0

                        entry["notes"].append(
                            "Trick Room reverses "
                            "normal speed advantage."
                        )

                entry["score"] = round(
                    entry["score"], 2
                )

                candidates.append(entry)

        scored_slots.append(candidates)

    return scored_slots


# ============================================================
# JOINT ACTION OPTIMIZATION
# ============================================================

def rank_joint_actions(
    scored_slots,
    observation,
):

    if len(scored_slots) != 2:
        return []

    combinations_scored = []

    for first, second in product(
        scored_slots[0],
        scored_slots[1],
    ):

        # Both slots cannot switch to one Pokemon.
        if (
            first["type"] == "switch"
            and second["type"] == "switch"
            and first.get("species")
            == second.get("species")
        ):
            continue

        score = (
            first["score"]
            + second["score"]
        )

        notes = []

        # Penalize allied spread damage.
        for action, teammate in (
            (first, second),
            (second, first),
        ):

            friendly_fire = action.get(
                "friendly_fire_score", 0
            )

            if friendly_fire <= 0:
                continue

            teammate_move = teammate.get(
                "move_id"
            )

            if teammate_move in PROTECT_MOVES:

                # Protect may fail, so retain
                # part of the friendly-fire penalty.
                penalty = friendly_fire * 0.25

                if teammate.get("notes"):
                    penalty = friendly_fire * 0.7

                notes.append(
                    "Teammate protection may reduce "
                    "friendly-fire damage."
                )

            elif teammate["type"] == "switch":

                # A switch changes the recipient of
                # allied spread damage. Exact effect
                # must be reconsidered by the LLM.
                penalty = friendly_fire * 0.8

                notes.append(
                    "Reevaluate friendly fire against "
                    "the incoming teammate."
                )

            else:

                penalty = friendly_fire * 1.3

                notes.append(
                    "Potential unnecessary friendly fire."
                )

            score -= penalty

        # Encourage Fake Out + speed control.
        moves = {
            first.get("move_id"),
            second.get("move_id"),
        }

        if (
            "fakeout" in moves
            and moves & {
                "tailwind",
                "trickroom",
            }
            and first["score"] >= 0
            and second["score"] >= 0
        ):

            score += 20

            notes.append(
                "Disruption plus speed-control setup."
            )

        # Avoid duplicate Tailwind setup.
        if (
            first.get("move_id") == "tailwind"
            and second.get("move_id") == "tailwind"
        ):

            score -= 40

        if (
            first.get("move_id") == "trickroom"
            and second.get("move_id") == "trickroom"
        ):

            score -= 50

        combinations_scored.append({

            "slot_0": {
                "option": first["option"],
                "target": first["target"],
            },

            "slot_1": {
                "option": second["option"],
                "target": second["target"],
            },

            "slot_0_action": (
                first.get("move_id")
                or first.get("species")
                or first["type"]
            ),

            "slot_1_action": (
                second.get("move_id")
                or second.get("species")
                or second["type"]
            ),

            "heuristic_score": round(
                score, 2
            ),

            "notes": notes,
        })

    combinations_scored.sort(
        key=lambda entry: (
            entry["heuristic_score"]
        ),
        reverse=True,
    )

    return combinations_scored[
        :TOP_JOINT_ACTIONS
    ]


# ============================================================
# SAFE DUPLICATE-SWITCH CORRECTION
# ============================================================

def repair_duplicate_switches(answer, state):

    if not isinstance(answer, dict):
        return answer

    if not state.legal_actions:
        return answer

    template = state.legal_actions[0].input.get(
        "action"
    ) or {}

    if template.get("type") != "doubles_turn":
        return answer

    slots = sorted(
        template.get("slots") or [],
        key=lambda slot: slot.get("slot", 0),
    )

    if len(slots) != 2:
        return answer

    chosen = []

    for number in range(2):

        selection = answer.get(
            f"slot_{number}"
        )

        if not isinstance(selection, dict):
            return answer

        index = selection.get("option")

        options = slots[number].get(
            "options"
        ) or []

        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < len(options)
        ):
            return answer

        chosen.append(options[index])

    first, second = chosen

    if (
        first.get("type") != "switch"
        or second.get("type") != "switch"
        or first.get("species")
        != second.get("species")
    ):
        return answer

    repaired = dict(answer)

    options = slots[1].get("options") or []

    alternatives = [
        index
        for index, option in enumerate(options)
        if option.get("type") == "switch"
        and option.get("species")
        != first.get("species")
    ]

    # Only repair when there is one
    # unambiguous alternative switch.
    if len(alternatives) == 1:

        repaired["slot_1"] = {
            "option": alternatives[0],
            "target": None,
        }

        return repaired

    pass_options = [
        index
        for index, option in enumerate(options)
        if option.get("type") == "pass"
    ]

    if (
        not alternatives
        and len(pass_options) == 1
        and all(
            option.get("type") in {
                "switch", "pass"
            }
            for option in options
        )
    ):

        repaired["slot_1"] = {
            "option": pass_options[0],
            "target": None,
        }

        return repaired

    # Ambiguous corrections go through the
    # normal validation and retry process.
    return answer


# ============================================================
# CLOCK AWARENESS
# ============================================================

def analyze_clock(observation):

    clock = observation.get("clock") or {}

    decision = clock.get(
        "decision_seconds_left"
    )

    bank = clock.get(
        "bank_seconds_left"
    )

    urgent = (
        isinstance(decision, (int, float))
        and decision < 15
    ) or (
        isinstance(bank, (int, float))
        and bank < 45
    )

    return {
        "decision_seconds_left": decision,

        "bank_seconds_left": bank,

        "urgent": urgent,

        "instruction": (
            "Time is limited. Select a sound legal "
            "action without excessive deliberation."
            if urgent
            else
            "Respect the remaining battle time bank."
        ),
    }


# ============================================================
# ADVANCED TACTICAL INSTRUCTIONS
# ============================================================

ADVANCED_STRATEGY = """
You are playing competitive Pokemon VGC doubles.

You receive advanced tactical rankings in addition to
the existing mathematical analysis and battle memory.

The advanced calculations supersede the earlier
numerical estimates when they disagree about special
move mechanics, terrain, priority or recoil.

IMPORTANT:
- Scores are heuristic recommendations, not exact
  HP damage or guaranteed knockout probabilities.
- Do not automatically choose the highest-scoring action.
- A high offensive score does not guarantee that the
  Pokemon survives long enough to attack.
- Account for enemy speed, priority and incoming threats.
- Consider potential enemy Protect and switches.
- Opponent STAB threat estimates describe possible
  attacks, not necessarily confirmed moves.
- Avoid overkill when both teammates attack one target.
- Coordinate Protect, switching and allied spread moves.
- Consider recoil and defensive stat reductions.
- Use speed control only when it benefits your team.
- Do not repeat Fake Out after its eligible entry turn.
- Avoid relying on consecutive Protect attempts.
- Consider priority-blocking abilities and terrain.
- Never assume an unknown opponent item or move.

TEAM PREVIEW:
- Consider the ranked lineups and lead pairs.
- Avoid leading two Pokemon vulnerable to the same
  likely enemy spread attack.
- Identify enemy speed-control and weather strategies.
- Bring Pokemon that counter the opponent's actual roster.
- Ensure the team has sufficient offensive pressure.

FINAL DECISION:
- You may choose any legal action, even if it does not
  appear among the top-ranked recommendations.
- Select both Pokemon's actions jointly.
- The server's legal actions remain authoritative.
- Follow the requested JSON schema exactly.
"""


# ============================================================
# ADVANCED AGENT
# ============================================================

class AdvancedAgent(OptimizedAgent):

    def _ask(
        self,
        choice,
        state,
        context,
        *,
        counter,
    ):

        if not (
            context.game_type or ""
        ).startswith("pokemon"):

            return super()._ask(
                choice,
                state,
                context,
                counter=counter,
            )

        observation = (
            state.raw.get("observation") or {}
        )

        tactical_analysis = {}

        try:

            if state.phase == "team_preview":

                tactical_analysis = rank_lineups(
                    observation
                )

                self._log(
                    "[advanced] Evaluated "
                    f"{tactical_analysis['lineups_evaluated']} "
                    "four-Pokemon lineups"
                )

            elif state.phase == "moving":

                memory = analyze_battle_memory(
                    observation
                )

                scored_slots = score_slot_options(
                    state,
                    observation,
                    memory,
                )

                joint_actions = rank_joint_actions(
                    scored_slots,
                    observation,
                )

                tactical_analysis = {

                    "terrain": get_terrain(
                        observation
                    ),

                    "incoming_threats": (
                        analyze_incoming_threats(
                            observation
                        )
                    ),

                    "top_joint_actions": joint_actions,

                    "special_move_analysis": [
                        [
                            {
                                "option": action["option"],
                                "target": action["target"],
                                "move": action.get("move_id"),
                                "effects": action.get(
                                    "opponent_effects", []
                                ),
                                "notes": action.get(
                                    "notes", []
                                ),
                            }
                            for action in slot
                            if action.get("type") == "move"
                            and (
                                action.get("notes")
                                or any(
                                    result.get("mechanical_notes")
                                    for result in action.get(
                                        "opponent_effects", []
                                    )
                                )
                            )
                        ]
                        for slot in scored_slots
                    ],

                    "clock": analyze_clock(
                        observation
                    ),
                }

                self._log(
                    "[advanced] "
                    f"Turn {observation.get('turn')}: "
                    f"{len(joint_actions)} ranked "
                    "joint action recommendations"
                )

                if joint_actions:

                    best = joint_actions[0]

                    self._log(
                        "[advanced] Top heuristic pair: "
                        f"{best['slot_0_action']} + "
                        f"{best['slot_1_action']} "
                        f"(score={best['heuristic_score']})"
                    )

            elif state.phase == "draft":

                tactical_analysis = {

                    "draft_priorities": [
                        "Balance physical and special offense.",
                        "Avoid overlapping major weaknesses.",
                        "Draft reliable speed control.",
                        "Counter the opponent's revealed roster.",
                        "Avoid relying on one narrow strategy.",
                        "Prioritize actual card movesets.",
                        "Consider weather and terrain synergy.",
                    ],
                }

        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
        ) as exc:

            self._log(
                "[advanced] Tactical analysis unavailable: "
                f"{type(exc).__name__}: {exc}"
            )

        original_build = choice.build

        def validated_build(answer):

            repaired = repair_missing_targets(
                answer,
                state,
            )

            repaired = repair_duplicate_switches(
                repaired,
                state,
            )

            return original_build(repaired)

        enriched_choice = replace(
            choice,

            prompt={
                **choice.prompt,

                "advanced_tactical_analysis": (
                    tactical_analysis
                ),

                "advanced_strategy": (
                    ADVANCED_STRATEGY
                ),
            },

            build=validated_build,
        )

        return super()._ask(
            enriched_choice,
            state,
            context,
            counter=counter,
        )


# ============================================================
# AGENT ENTRY POINT
# ============================================================

def create_agent():

    load_dotenv()

    return AdvancedAgent(
        provider_from_env()
    )
