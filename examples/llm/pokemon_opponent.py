
"""Opponent action and threat prediction.

Combines observed draft configurations, move metadata,
damage distributions, effective speed and battle history.

Candidate actions are hypotheses, not knowledge of the
opponent's selected action.
"""

from __future__ import annotations

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_damage import (
    estimate_damage,
    grounded,
)

from examples.llm.pokemon_dynamic import (
    DynamicBattleState,
    estimate_effective_speed,
)

from examples.llm.pokemon_moves import (
    get_pokemon_moves,
    effective_move_priority,
    get_move_metadata,
)

from examples.analytical_agent import is_alive


# ============================================================
# CONFIGURATION
# ============================================================

FLINCH_IMMUNE_ABILITIES = {
    "innerfocus",
    "shielddust",
}

POWDER_MOVES = {
    "spore",
    "ragepowder",
    "sleeppowder",
    "stunspore",
    "poisonpowder",
}

PRIORITY_BLOCKING_ABILITIES = {
    "armortail",
    "queenlymajesty",
    "dazzling",
}

CONDITIONAL_MOVES = {
    "suckerpunch": (
        "Target must select an eligible damaging "
        "move and must not have already acted."
    ),

    "fakeout": (
        "Normally only succeeds on the user's "
        "first actionable turn after entering."
    ),
}


# ============================================================
# CURRENT BATTLE ATTRIBUTES
# ============================================================

def enrich_pokemon(
    pokemon,
    memory,
    dynamic,
    opponent=False,
):

    """Fill missing attributes without restoring
    items that have already been removed.
    """

    result = dict(pokemon)

    card = memory.get_card(
        pokemon.get("species")
    ) or {}

    item = dynamic.get_item(
        pokemon, opponent
    )

    ability = dynamic.get_ability(
        pokemon, opponent
    )

    if item is None:

        item = normalize(
            card.get("item")
        )

    if ability is None:

        ability = normalize(
            card.get("ability")
        )

    result["item"] = item

    result["ability"] = ability

    return result


def enriched_observation(
    observation,
    memory,
    dynamic,
):

    result = dict(observation)

    for key, opponent in [
        ("active_pokemon", False),
        ("opponent_active_pokemon", True),
    ]:

        result[key] = [

            enrich_pokemon(
                pokemon,
                memory,
                dynamic,
                opponent=opponent,
            )

            if is_alive(pokemon)
            else pokemon

            for pokemon in (
                observation.get(key) or []
            )
        ]

    return result


# ============================================================
# MOVE ELIGIBILITY
# ============================================================

def check_move_eligibility(
    attacker,
    move,
    dynamic,
    opponent=True,
):

    move_id = normalize(
        move.get("id")
    )

    category = normalize(
        move.get("category")
    )

    item = normalize(
        attacker.get("item")
    )

    ability = normalize(
        attacker.get("ability")
    )

    notes = []

    # ----------------------------------------
    # First-turn moves
    # ----------------------------------------

    if move_id in {
        "fakeout",
        "firstimpression",
    }:

        eligible = dynamic.first_turn_on_field(
            attacker,
            opponent=opponent,
        )

        if eligible is False:

            return {
                "usable": False,
                "notes": [
                    "First-turn requirement not met."
                ],
            }

        if eligible is None:

            notes.append(
                "Field-entry timing is uncertain."
            )

    # ----------------------------------------
    # Assault Vest
    # ----------------------------------------

    if (
        item == "assaultvest"
        and category == "status"
    ):

        return {
            "usable": False,
            "notes": [
                "Assault Vest prevents status moves."
            ],
        }

    # ----------------------------------------
    # Choice-item move locking
    # ----------------------------------------

    if item in {
        "choiceband",
        "choicespecs",
        "choicescarf",
    }:

        key = dynamic.get_key(
            attacker,
            opponent,
        )

        previous = dynamic.last_moves.get(
            key
        )

        if (
            previous
            and previous["move"] != move_id
        ):

            notes.append(
                "May be unavailable because of "
                "Choice-item move locking."
            )

            return {
                "usable": False,
                "notes": notes,
            }

    # ----------------------------------------
    # Status restrictions
    # ----------------------------------------

    status = normalize(
        attacker.get("status")
    )

    if status in {
        "slp",
        "sleep",
        "frz",
        "freeze",
    }:

        notes.append(
            "Status may prevent move execution."
        )

    if status in {
        "par",
        "paralysis",
    }:

        notes.append(
            "Paralysis may prevent move execution."
        )

    # ----------------------------------------
    # Conditional execution
    # ----------------------------------------

    if move_id in CONDITIONAL_MOVES:

        notes.append(
            CONDITIONAL_MOVES[move_id]
        )

    if move_id == "protect":

        streak = dynamic.protect_streak(
            attacker,
            opponent=opponent,
        )

        if streak:

            notes.append(
                "Consecutive Protect use may "
                "reduce success probability."
            )

    return {
        "usable": True,
        "notes": notes,
    }


# ============================================================
# TARGET-SPECIFIC RESTRICTIONS
# ============================================================

def target_block_reason(
    attacker,
    defender,
    move,
    observation,
    priority,
):

    move_id = normalize(
        move.get("id")
    )

    move_type = normalize(
        move.get("type")
    )

    category = normalize(
        move.get("category")
    )

    attacker_ability = normalize(
        attacker.get("ability")
    )

    defender_ability = normalize(
        defender.get("ability")
    )

    defender_item = normalize(
        defender.get("item")
    )

    defender_types = {
        normalize(t)

        for t in (
            defender.get("types") or []
        )
    }

    fields = {
        normalize(key)

        for key in (
            observation.get("fields") or {}
        )
    }

    # ----------------------------------------
    # Psychic Terrain
    # ----------------------------------------

    if (
        priority > 0
        and "psychicterrain" in fields
        and grounded(defender, observation)
    ):

        return "Psychic Terrain blocks priority."

    # ----------------------------------------
    # Priority-blocking abilities
    # ----------------------------------------

    if priority > 0:

        allied_abilities = {

            normalize(pokemon.get("ability"))

            for pokemon in (
                observation.get("active_pokemon")
                or []
            )

            if is_alive(pokemon)
        }

        if (
            allied_abilities
            & PRIORITY_BLOCKING_ABILITIES
        ):

            return (
                "Defending side blocks "
                "opposing priority moves."
            )

    # ----------------------------------------
    # Prankster immunity
    # ----------------------------------------

    if (
        attacker_ability == "prankster"
        and category == "status"
        and "dark" in defender_types
        and not defender.get("is_terastallized")
    ):

        return (
            "Dark-type target is immune "
            "to opposing Prankster status moves."
        )

    # ----------------------------------------
    # Powder immunities
    # ----------------------------------------

    if move_id in POWDER_MOVES:

        if (
            "grass" in defender_types
            or defender_item == "safetygoggles"
            or defender_ability == "overcoat"
        ):

            return "Target is immune to powder moves."

    # ----------------------------------------
    # Sleep prevention
    # ----------------------------------------

    if move_id in {"spore", "yawn"}:

        if defender.get("status"):

            return (
                "Target already has a "
                "nonvolatile status condition."
            )

        if (
            "electricterrain" in fields
            and grounded(
                defender,
                observation,
            )
        ):

            return "Electric Terrain prevents sleep."

        if (
            "mistyterrain" in fields
            and grounded(
                defender,
                observation,
            )
        ):

            return (
                "Misty Terrain prevents status."
            )

        if defender_ability in {
            "insomnia",
            "vitalspirit",
            "sweetveil",
            "purifyingsalt",
        }:

            return "Ability may prevent sleep."

    # ----------------------------------------
    # Other status immunities
    # ----------------------------------------

    if move_id == "willowisp":

        if "fire" in defender_types:

            return "Fire types cannot be burned."

        if defender_ability in {
            "waterveil",
            "waterbubble",
        }:

            return "Ability prevents burn."

    if move_id == "thunderwave":

        if (
            "ground" in defender_types
            or "electric" in defender_types
        ):

            return (
                "Target is immune to Thunder Wave."
            )

    return None


# ============================================================
# MOVE ORDER PREDICTION
# ============================================================

def probability_moves_first(
    priority_a,
    speed_a,
    priority_b,
    speed_b,
    trick_room=False,
):

    """Approximate ordering before mid-turn changes.

    A speed tie is represented as 0.5.
    Unknown speed returns None.
    """

    if priority_a > priority_b:
        return 1.0

    if priority_a < priority_b:
        return 0.0

    if speed_a is None or speed_b is None:
        return None

    if speed_a == speed_b:
        return 0.5

    if trick_room:

        return float(speed_a < speed_b)

    return float(speed_a > speed_b)


# ============================================================
# THREAT SCORING
# ============================================================

def calculate_threat_score(
    damage,
    flinch_possible=False,
    conditional=False,
):

    """Heuristic threat score.

    Not a probability that the opponent will choose
    this move.
    """

    if damage is None:
        return 0.0

    max_hp = max(
        1, damage["target_max_hp"]
    )

    useful_fraction = (
        damage["expected_useful_damage"]
        / max_hp
    )

    ko = damage[
        "estimated_ko_probability"
    ]

    score = (
        100 * useful_fraction
        + 100 * ko
    )

    if flinch_possible:

        score += 25

    # Downweight moves whose execution depends
    # on unknown opposing action choices.
    if conditional:

        score *= 0.7

    return round(score, 2)


# ============================================================
# PREDICT OPPONENT ATTACKS
# ============================================================

def analyze_opponent_threats(
    observation,
    memory,
):

    dynamic = DynamicBattleState(
        observation
    )

    observation = enriched_observation(
        observation,
        memory,
        dynamic,
    )

    allies = [

        pokemon

        for pokemon in (
            observation.get("active_pokemon")
            or []
        )

        if is_alive(pokemon)
    ]

    opponents = [

        pokemon

        for pokemon in (
            observation.get(
                "opponent_active_pokemon"
            ) or []
        )

        if is_alive(pokemon)
    ]

    threats = []

    support_options = []

    excluded_moves = []

    unsupported_moves = []

    for enemy in opponents:

        move_info = get_pokemon_moves(
            enemy,
            memory,
        )

        speed_info = estimate_effective_speed(
            enemy,
            observation,
            memory,
            dynamic,
            opponent=True,
        )

        enemy_speed = (
            speed_info["effective_speed"]
            if speed_info
            else None
        )

        for move in move_info[
            "candidate_moves"
        ]:

            move_id = move["id"]

            eligibility = check_move_eligibility(
                enemy,
                move,
                dynamic,
                opponent=True,
            )

            if not eligibility["usable"]:

                excluded_moves.append({
                    "opponent": enemy["species"],
                    "move": move_id,
                    "reasons": eligibility["notes"],
                })

                continue

            priority = effective_move_priority(
                enemy,
                move,
                observation,
                ability=enemy.get("ability"),
            )

            # ----------------------------------------
            # SUPPORT MOVES
            # ----------------------------------------

            if move["category"] == "STATUS":

                possible_targets = []

                blocked_targets = []

                if move["target"] == "NORMAL":

                    for ally in allies:

                        blocked = target_block_reason(
                            enemy,
                            ally,
                            move,
                            observation,
                            priority,
                        )

                        if blocked:

                            blocked_targets.append({
                                "target": ally["species"],
                                "reason": blocked,
                            })

                        else:

                            possible_targets.append(
                                ally["species"]
                            )

                support_options.append({
                    "opponent": enemy["species"],

                    "move": move_id,

                    "priority": priority,

                    "effective_speed": enemy_speed,

                    "tags": move["tags"],

                    "target_type": move["target"],

                    "possible_targets": (
                        possible_targets
                    ),

                    "blocked_targets": (
                        blocked_targets
                    ),

                    "notes": eligibility["notes"],
                })

                continue

            # ----------------------------------------
            # DAMAGING MOVES
            # ----------------------------------------

            spread = (
                move["target"]
                == "ALL_ADJACENT_FOES"
                and len(allies) > 1
            ) or (
                move["target"]
                == "ALL_ADJACENT"
                and (
                    len(allies)
                    + len(opponents) - 1
                ) > 1
            )

            for ally in allies:

                blocked = target_block_reason(
                    enemy,
                    ally,
                    move,
                    observation,
                    priority,
                )

                if blocked:

                    continue

                damage = estimate_damage(
                    enemy,
                    ally,
                    move,
                    observation,
                    memory,

                    attacker_is_opponent=True,

                    defender_is_opponent=False,

                    spread=spread,
                )

                if damage is None:

                    unsupported_moves.append({
                        "opponent": enemy["species"],

                        "move": move_id,

                        "target": ally["species"],

                        "reason": (
                            "Damage estimator does "
                            "not support this case."
                        ),
                    })

                    continue

                target_ability = normalize(
                    ally.get("ability")
                )

                target_item = normalize(
                    ally.get("item")
                )

                flinch_possible = (
                    move_id == "fakeout"
                    and damage["maximum_damage"] > 0
                    and target_ability
                    not in FLINCH_IMMUNE_ABILITIES
                    and target_item != "covertcloak"
                )

                conditional = (
                    move_id == "suckerpunch"
                )

                ally_speed_info = (
                    estimate_effective_speed(
                        ally,
                        observation,
                        memory,
                        dynamic,
                        opponent=False,
                    )
                )

                ally_speed = (
                    ally_speed_info[
                        "effective_speed"
                    ]

                    if ally_speed_info
                    else None
                )

                fields = {
                    normalize(key)

                    for key in (
                        observation.get("fields")
                        or {}
                    )
                }

                trick_room = (
                    "trickroom" in fields
                )

                before_normal_attack = (
                    probability_moves_first(
                        priority,
                        enemy_speed,
                        0,
                        ally_speed,
                        trick_room,
                    )
                )

                score = calculate_threat_score(
                    damage,
                    flinch_possible=flinch_possible,
                    conditional=conditional,
                )

                threats.append({
                    "opponent": enemy["species"],

                    "target": ally["species"],

                    "move": move_id,

                    "priority": priority,

                    "opponent_speed": enemy_speed,

                    "target_speed": ally_speed,

                    "target_hp": (
                        damage["target_current_hp"]
                    ),

                    "target_max_hp": (
                        damage["target_max_hp"]
                    ),

                    "minimum_damage": (
                        damage["minimum_damage"]
                    ),

                    "maximum_damage": (
                        damage["maximum_damage"]
                    ),

                    "expected_useful_damage": (
                        damage["expected_useful_damage"]
                    ),

                    "conditional_ko_probability": (
                        damage[
                            "estimated_ko_probability"
                        ]
                    ),

                    "moves_before_normal_attack": (
                        before_normal_attack
                    ),

                    "fake_out_flinch_possible": (
                        flinch_possible
                    ),

                    "conditional_execution": (
                        conditional
                    ),

                    "spread": spread,

                    # Preserve full numerical information
                    # for internal battle simulation.
                    "damage_result": damage,

                    "accuracy": damage["accuracy"],

                    "defender_item": damage.get(
                        "defender_item"
                    ),

                    "threat_score": score,

                    "notes": (
                        eligibility["notes"]
                        + damage["notes"]
                    ),
                })

        for move_id in move_info[
            "unknown_moves"
        ]:

            unsupported_moves.append({
                "opponent": enemy["species"],
                "move": move_id,
                "reason": "Unknown move metadata.",
            })

    threats.sort(
        key=lambda threat: threat["threat_score"],
        reverse=True,
    )

    return {
        "turn": observation.get("turn"),

        "attack_threats": threats,

        "support_options": support_options,

        "excluded_moves": excluded_moves,

        "unsupported_moves": unsupported_moves,

        "note": (
            "Threat scores rank potential danger. "
            "They are not probabilities of opponent "
            "action selection. Damage and KO estimates "
            "are conditional on move execution."
        ),
    }


# ============================================================
# TARGET-SPECIFIC RISK SUMMARIES
# ============================================================

def summarize_target_risks(
    observation,
    threat_analysis,
):

    summaries = []

    for ally in (
        observation.get("active_pokemon")
        or []
    ):

        if not is_alive(ally):
            continue

        species = ally["species"]

        relevant = [

            threat

            for threat in threat_analysis[
                "attack_threats"
            ]

            if threat["target"] == species
        ]

        early_ko_threats = [

            threat

            for threat in relevant

            if (
                threat[
                    "conditional_ko_probability"
                ] >= 0.5

                and threat[
                    "moves_before_normal_attack"
                ] == 1.0
            )
        ]

        fake_out_threats = [

            threat

            for threat in relevant

            if threat[
                "fake_out_flinch_possible"
            ]
        ]

        priority_threats = [

            threat

            for threat in relevant

            if threat["priority"] > 0
            and threat["maximum_damage"] > 0
        ]

        warnings = []

        if early_ko_threats:

            warnings.append(
                "May be knocked out before "
                "executing a normal-priority move."
            )

        if fake_out_threats:

            warnings.append(
                "Eligible opposing Fake Out "
                "may prevent move execution."
            )

        if priority_threats:

            warnings.append(
                "Speed advantage does not "
                "override move priority."
            )

        summaries.append({
            "pokemon": species,

            "current_hp": ally.get(
                "current_hp"
            ),

            "early_ko_threats": (
                early_ko_threats[:5]
            ),

            "fake_out_threats": (
                fake_out_threats
            ),

            "priority_threats": (
                priority_threats[:5]
            ),

            "top_damage_threats": relevant[:5],

            "warnings": warnings,
        })

    return summaries
