"""Convert tournament observations into simulation inputs.

Preserves legal allied option and target indices.

Incomplete or unsupported actions are explicitly marked
rather than silently treated as harmless moves.
"""

from __future__ import annotations

from copy import deepcopy

from examples.llm.pokemon_stats import (
    normalize,
    estimate_hp,
)

from examples.analytical_agent import is_alive

from examples.llm.pokemon_dynamic import (
    DynamicBattleState,
    estimate_effective_speed,
)

from examples.llm.pokemon_opponent import (
    enriched_observation,
    check_move_eligibility,
)

from examples.llm.pokemon_moves import (
    effective_move_priority,
)

from examples.llm.pokemon_damage import (
    estimate_damage,
)

from examples.llm.pokemon_turn_simulator import (
    create_combatant,
)


SPREAD_TARGETS = {
    "ALL_ADJACENT",
    "ALL_ADJACENT_FOES",
}

CONDITIONAL_ATTACKS = {
    "suckerpunch",
}

SIMULATED_SUPPORT_MOVES = {
    "protect",
    "tailwind",
    "trickroom",
    "taunt",
}


# ============================================================
# BOARD POSITION MAPPING
# ============================================================

def board_position_id(position):

    return {
        -1: "ally0",
        -2: "ally1",
        1: "enemy0",
        2: "enemy1",
    }.get(position)


# ============================================================
# COMBATANT CONVERSION
# ============================================================

def build_simulation_state(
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

    combatants = {}

    pokemon_by_id = {}

    missing = []

    for side, key, prefix, opponent in [
        (
            "ally",
            "active_pokemon",
            "ally",
            False,
        ),
        (
            "opponent",
            "opponent_active_pokemon",
            "enemy",
            True,
        ),
    ]:

        for slot, pokemon in enumerate(
            observation.get(key) or []
        ):

            if not is_alive(pokemon):
                continue

            identifier = f"{prefix}{slot}"

            stats = memory.get_stats(
                pokemon
            )

            speed = estimate_effective_speed(
                pokemon,
                observation,
                memory,
                dynamic,
                opponent=opponent,
            )

            if stats is None or speed is None:

                missing.append({
                    "identifier": identifier,
                    "species": pokemon.get(
                        "species"
                    ),
                    "reason": (
                        "Missing reconstructed "
                        "stats or Speed."
                    ),
                })

                continue

            hp = estimate_hp(
                pokemon,
                stats,
                opponent=opponent,
            )

            if hp is None:

                missing.append({
                    "identifier": identifier,
                    "species": pokemon.get(
                        "species"
                    ),
                    "reason": "Missing HP estimate.",
                })

                continue

            combatant = create_combatant(
                identifier,
                side,
                hp["current_hp"],
                hp["max_hp"],
                speed=speed["effective_speed"],
                ability=speed["ability"],
                item=speed["item"],
            )

            combatant["species"] = pokemon[
                "species"
            ]

            combatant["hp_estimated"] = opponent

            combatant["types"] = [
                normalize(pokemon_type)

                for pokemon_type in (
                    pokemon.get("types") or []
                )
            ]

            combatant["boosts"].update(
                deepcopy(
                    pokemon.get("boosts") or {}
                )
            )

            combatant["status"] = pokemon.get(
                "status"
            )

            combatant["original_observation"] = (
                deepcopy(pokemon)
            )

            combatants[identifier] = combatant

            pokemon_by_id[identifier] = pokemon

    tailwind_sides = set()

    for side, condition_key in [
        ("ally", "side_conditions"),
        ("opponent", "opponent_side_conditions"),
    ]:

        conditions = {
            normalize(key)

            for key in (
                observation.get(condition_key)
                or {}
            )
        }

        if "tailwind" in conditions:

            tailwind_sides.add(side)

    fields = {
        normalize(key)

        for key in (
            observation.get("fields") or {}
        )
    }

    return {
        "combatants": combatants,

        "tailwind_sides": tailwind_sides,

        "trick_room": "trickroom" in fields,

        "pokemon_by_id": pokemon_by_id,

        "observation": observation,

        "dynamic": dynamic,

        "missing_combatants": missing,

        "complete": not missing,
    }


# ============================================================
# PROTECT PROBABILITY
# ============================================================

def approximate_protect_probability(
    pokemon,
    dynamic,
    opponent=False,
):

    streak = dynamic.protect_streak(
        pokemon,
        opponent=opponent,
    )

    # Approximation based on consecutive attempts.
    # Success/failure history needs separate tracking.
    return 3.0 ** (-streak)


# ============================================================
# LEGAL ACTION TEMPLATE
# ============================================================

def get_doubles_template(raw_state):

    legal = raw_state.get(
        "legal_actions"
    ) or {}

    for entry in legal.get("actions", []):

        template = (
            entry.get("input") or {}
        ).get("action") or {}

        if template.get("type") == "doubles_turn":

            return template

    return None


def resolve_legal_target(
    target,
    target_option,
    pokemon_by_id,
):

    identifier = board_position_id(
        target
    )

    if identifier not in pokemon_by_id:

        return None

    pokemon = pokemon_by_id[identifier]

    expected_species = normalize(
        target_option.get("species")
    )

    actual_species = normalize(
        pokemon.get("species")
    )

    if (
        expected_species
        and actual_species != expected_species
    ):

        return None

    return identifier


# ============================================================
# ALLIED LEGAL ACTION CONVERSION
# ============================================================


# ============================================================
# AUTOMATIC RETARGETING PREDICTIONS
# ============================================================

def attach_retarget_predictions(
    action,
    attacker,
    move,
    memory,
    simulation_state,
    opponent=False,
):

    action["can_retarget"] = False

    action["retarget_damage_by_target"] = {}

    if action["type"] != "attack":

        return

    if str(
        move.get("target", "")
    ).upper() != "NORMAL":

        return

    if len(action["damage_by_target"]) != 1:

        return

    original = next(
        iter(action["damage_by_target"])
    )

    target_prefix = (
        "ally" if opponent else "enemy"
    )

    if not original.startswith(target_prefix):

        return

    action["can_retarget"] = True

    observation = simulation_state[
        "observation"
    ]

    pokemon_by_id = simulation_state[
        "pokemon_by_id"
    ]

    for identifier, defender in (
        pokemon_by_id.items()
    ):

        if not identifier.startswith(
            target_prefix
        ):

            continue

        if identifier == original:

            continue

        prediction = estimate_damage(
            attacker,
            defender,
            move,
            observation,
            memory,

            attacker_is_opponent=opponent,

            defender_is_opponent=not opponent,

            spread=False,
        )

        if prediction is None:

            action["supported"] = False

            action["notes"].append(
                "Missing alternative retarget "
                f"prediction for {identifier}."
            )

            continue

        action[
            "retarget_damage_by_target"
        ][identifier] = prediction


def build_allied_actions(
    raw_state,
    memory,
    simulation_state,
):

    observation = simulation_state[
        "observation"
    ]

    dynamic = simulation_state["dynamic"]

    pokemon_by_id = simulation_state[
        "pokemon_by_id"
    ]

    template = get_doubles_template(
        raw_state
    )

    if template is None:

        return {}

    moves_by_slot = observation.get(
        "available_moves"
    ) or []

    actions = {}

    for slot_data in template.get(
        "slots", []
    ):

        slot = slot_data["slot"]

        actor = f"ally{slot}"

        attacker = pokemon_by_id.get(actor)

        candidates = []

        moves = (
            moves_by_slot[slot]
            if slot < len(moves_by_slot)
            else []
        ) or []

        move_lookup = {
            normalize(move["id"]): move

            for move in moves
        }

        for index, option in enumerate(
            slot_data.get("options") or []
        ):

            action_type = option.get("type")

            base = {
                "actor": actor,

                "slot": slot,

                "option": index,

                "target": None,

                "type": action_type,

                "move": None,

                "priority": None,

                "damage_by_target": {},

                "supported": False,

                "notes": [],
            }

            if action_type == "pass":

                base["notes"] = [
                    "Pass requires no action."
                ]

                candidates.append(base)

                continue

            if action_type == "switch":

                base["species"] = option.get(
                    "species"
                )

                base["notes"] = [
                    "Switching not yet simulated."
                ]

                candidates.append(base)

                continue

            if action_type != "move":

                candidates.append(base)

                continue

            move_id = normalize(
                option.get("move_id")
            )

            move = move_lookup.get(move_id)

            for target in option.get(
                "targets"
            ) or [None]:

                action = {
                    **base,
                    "move": move_id,
                    "target": target,
                    "notes": [],
                    "damage_by_target": {},
                }

                candidates.append(action)

                if attacker is None or move is None:

                    action["notes"].append(
                        "Missing attacker or move."
                    )

                    continue

                eligibility = check_move_eligibility(
                    attacker,
                    move,
                    dynamic,
                    opponent=False,
                )

                if not eligibility["usable"]:

                    action["notes"].extend(
                        eligibility["notes"]
                    )

                    continue

                action["priority"] = (
                    effective_move_priority(
                        attacker,
                        move,
                        observation,
                        ability=attacker.get(
                            "ability"
                        ),
                    )
                )

                category = normalize(
                    move.get("category")
                )

                target_type = str(
                    move.get("target", "")
                ).upper()

                action["target_type"] = target_type

                # ----------------------------
                # PROTECT
                # ----------------------------

                if move_id == "protect":

                    action["type"] = "support"

                    action["supported"] = True

                    action["success_probability"] = (
                        approximate_protect_probability(
                            attacker,
                            dynamic,
                        )
                    )

                    continue

                # ----------------------------
                # OTHER SUPPORT MOVES
                # ----------------------------

                if category == "status":

                    action["type"] = "support"

                    if move_id in {
                        "tailwind",
                        "trickroom",
                    }:

                        action["supported"] = (
                            simulation_state["complete"]
                        )

                        action["support_targets"] = []

                        continue

                    if move_id == "taunt":

                        target_option = next(
                            (
                                entry

                                for entry in (
                                    option.get(
                                        "target_options"
                                    ) or []
                                )

                                if entry.get("target")
                                == target
                            ),

                            None,
                        )

                        if target_option is None:

                            action["notes"].append(
                                "Missing Taunt target."
                            )

                            continue

                        target_id = resolve_legal_target(
                            target,
                            target_option,
                            pokemon_by_id,
                        )

                        if target_id is None:

                            action["notes"].append(
                                "Unresolved Taunt target."
                            )

                            continue

                        action["support_targets"] = [
                            target_id
                        ]

                        action["success_probability"] = (
                            1.0
                        )

                        action["supported"] = (
                            simulation_state["complete"]
                        )

                        continue

                    action["notes"].append(
                        "Support effect not yet simulated."
                    )

                    continue

                if move_id in CONDITIONAL_ATTACKS:

                    action["notes"].append(
                        "Conditional attack not yet simulated."
                    )

                    continue

                # ----------------------------
                # DAMAGING MOVES
                # ----------------------------

                action["type"] = "attack"

                target_ids = []

                if target_type in SPREAD_TARGETS:

                    target_ids = [
                        identifier

                        for identifier in pokemon_by_id

                        if identifier.startswith(
                            "enemy"
                        )
                    ]

                    if target_type == "ALL_ADJACENT":

                        target_ids.extend(
                            identifier

                            for identifier in pokemon_by_id

                            if identifier.startswith(
                                "ally"
                            )
                            and identifier != actor
                        )

                else:

                    target_option = next(
                        (
                            entry

                            for entry in (
                                option.get(
                                    "target_options"
                                ) or []
                            )

                            if entry.get("target")
                            == target
                        ),
                        None,
                    )

                    if target_option is None:

                        action["notes"].append(
                            "Missing legal target metadata."
                        )

                        continue

                    target_id = resolve_legal_target(
                        target,
                        target_option,
                        pokemon_by_id,
                    )

                    if target_id is None:

                        action["notes"].append(
                            "Could not resolve target."
                        )

                        continue

                    # Exclude deliberate allied attacks
                    # for this initial tactical search.
                    if target_id.startswith("ally"):

                        action["notes"].append(
                            "Intentional allied targeting "
                            "not included in initial search."
                        )

                        continue

                    target_ids = [target_id]

                if not target_ids:

                    action["notes"].append(
                        "No resolved attack targets."
                    )

                    continue

                spread = (
                    target_type in SPREAD_TARGETS
                    and len(target_ids) > 1
                )

                complete = True

                for target_id in target_ids:

                    defender = pokemon_by_id[
                        target_id
                    ]

                    prediction = estimate_damage(
                        attacker,
                        defender,
                        move,
                        observation,
                        memory,
                        attacker_is_opponent=False,
                        defender_is_opponent=(
                            target_id.startswith(
                                "enemy"
                            )
                        ),
                        spread=spread,
                    )

                    if prediction is None:

                        complete = False

                        action["notes"].append(
                            "Missing damage prediction "
                            f"for {target_id}."
                        )

                        continue

                    action[
                        "damage_by_target"
                    ][target_id] = prediction

                action["supported"] = (
                    complete
                    and bool(
                        action["damage_by_target"]
                    )
                    and simulation_state["complete"]
                )

        for action in candidates:

            if (
                action["supported"]
                and action["type"] == "attack"
            ):

                move = move_lookup.get(
                    action["move"]
                )

                if move is not None:

                    attach_retarget_predictions(
                        action,
                        attacker,
                        move,
                        memory,
                        simulation_state,
                        opponent=False,
                    )

        actions[actor] = candidates

    return actions


# ============================================================
# MAIN ADAPTER
# ============================================================

def adapt_battle(
    raw_state,
    memory,
):

    observation = raw_state.get(
        "observation"
    ) or {}

    state = build_simulation_state(
        observation,
        memory,
    )

    state["allied_actions"] = (
        build_allied_actions(
            raw_state,
            memory,
            state,
        )
    )

    return state


# ============================================================
# OPPONENT ACTION CONVERSION
# ============================================================

def find_species_identifier(
    pokemon_by_id,
    species,
    prefix,
):

    matches = [
        identifier

        for identifier, pokemon in (
            pokemon_by_id.items()
        )

        if identifier.startswith(prefix)

        and normalize(
            pokemon.get("species")
        ) == normalize(species)
    ]

    if len(matches) != 1:

        return None

    return matches[0]


def convert_opponent_action(
    action,
    memory,
    simulation_state,
):

    from examples.llm.pokemon_moves import (
        get_move_metadata,
    )

    observation = simulation_state[
        "observation"
    ]

    pokemon_by_id = simulation_state[
        "pokemon_by_id"
    ]

    dynamic = simulation_state["dynamic"]

    actor = f'enemy{action["slot"]}'

    attacker = pokemon_by_id.get(actor)

    move_id = normalize(
        action.get("move")
    )

    converted = {
        "actor": actor,

        "slot": action["slot"],

        "type": action["type"],

        "move": move_id,

        "priority": action.get("priority"),

        "target_type": action.get(
            "target_type"
        ),

        "damage_by_target": {},

        "supported": False,

        "heuristic_score": action.get(
            "heuristic_score", 0
        ),

        "notes": list(
            action.get("notes") or []
        ),
    }

    if attacker is None:

        converted["notes"].append(
            "Missing opposing combatant."
        )

        return converted

    if normalize(attacker["species"]) != normalize(
        action["actor"]
    ):

        converted["notes"].append(
            "Opponent slot identity mismatch."
        )

        return converted

    if action["type"] == "unknown":

        converted["notes"].append(
            "Unknown opponent action."
        )

        return converted

    if converted["priority"] is None:

        converted["notes"].append(
            "Missing action priority."
        )

        return converted

    # --------------------------------------------
    # PROTECT
    # --------------------------------------------

    if move_id == "protect":

        converted["type"] = "support"

        converted["supported"] = True

        converted["success_probability"] = (
            approximate_protect_probability(
                attacker,
                dynamic,
                opponent=True,
            )
        )

        return converted

    # --------------------------------------------
    # UNSUPPORTED SUPPORT ACTIONS
    # --------------------------------------------

    if action["type"] != "attack":

        if move_id in {
            "tailwind",
            "trickroom",
        }:

            converted["type"] = "support"

            converted["supported"] = (
                simulation_state["complete"]
            )

            converted["support_targets"] = []

            return converted

        if move_id == "taunt":

            target_ids = []

            for species in action.get(
                "targets", []
            ):

                identifier = find_species_identifier(
                    pokemon_by_id,
                    species,
                    "ally",
                )

                if identifier is None:

                    converted["notes"].append(
                        "Unresolved opponent Taunt target."
                    )

                    return converted

                target_ids.append(identifier)

            if len(target_ids) != 1:

                converted["notes"].append(
                    "Expected one Taunt target."
                )

                return converted

            converted["type"] = "support"

            converted["support_targets"] = target_ids

            converted["success_probability"] = 1.0

            converted["supported"] = (
                simulation_state["complete"]
            )

            return converted

        converted["notes"].append(
            "Support effect not yet simulated."
        )

        return converted

    if move_id in CONDITIONAL_ATTACKS:

        converted["notes"].append(
            "Conditional attack not yet simulated."
        )

        return converted

    move = get_move_metadata(move_id)

    if move is None:

        converted["notes"].append(
            "Missing opponent move metadata."
        )

        return converted

    # --------------------------------------------
    # RESOLVE EXPECTED TARGETS
    # --------------------------------------------

    target_type = move["target"]

    target_ids = []

    if target_type in SPREAD_TARGETS:

        target_ids = [
            identifier

            for identifier in pokemon_by_id

            if identifier.startswith("ally")
        ]

        if target_type == "ALL_ADJACENT":

            target_ids.extend(
                identifier

                for identifier in pokemon_by_id

                if identifier.startswith("enemy")

                and identifier != actor
            )

    else:

        for species in action.get(
            "targets", []
        ):

            identifier = find_species_identifier(
                pokemon_by_id,
                species,
                "ally",
            )

            if identifier is None:

                converted["notes"].append(
                    "Could not resolve opponent target."
                )

                return converted

            target_ids.append(identifier)

    if not target_ids:

        converted["notes"].append(
            "No resolved attack targets."
        )

        return converted

    spread = (
        target_type in SPREAD_TARGETS

        and len(target_ids) > 1
    )

    complete = simulation_state["complete"]

    # --------------------------------------------
    # PRESERVE OR RECONSTRUCT DAMAGE PREDICTIONS
    # --------------------------------------------

    existing_predictions = {}

    for threat in action.get(
        "damage_threats", []
    ):

        identifier = find_species_identifier(
            pokemon_by_id,
            threat["target"],
            "ally",
        )

        prediction = threat.get(
            "damage_result"
        )

        if identifier and prediction is not None:

            existing_predictions[
                identifier
            ] = prediction

    for target_id in target_ids:

        prediction = existing_predictions.get(
            target_id
        )

        if prediction is None:

            defender = pokemon_by_id[
                target_id
            ]

            # Recalculate for missing spread targets
            # and opposing friendly-fire targets.
            prediction = estimate_damage(
                attacker,
                defender,
                move,
                observation,
                memory,

                attacker_is_opponent=True,

                defender_is_opponent=(
                    target_id.startswith("enemy")
                ),

                spread=spread,
            )

        if prediction is None:

            complete = False

            converted["notes"].append(
                "Missing damage prediction "
                f"for {target_id}."
            )

            continue

        converted[
            "damage_by_target"
        ][target_id] = prediction

    converted["supported"] = (
        complete

        and bool(
            converted["damage_by_target"]
        )
    )

    if converted["supported"]:

        attach_retarget_predictions(
            converted,
            attacker,
            move,
            memory,
            simulation_state,
            opponent=True,
        )

    return converted


def convert_opponent_pairs(
    opponent_pairs,
    memory,
    simulation_state,
):

    converted_pairs = []

    for pair in opponent_pairs:

        actions = [
            convert_opponent_action(
                action,
                memory,
                simulation_state,
            )

            for action in pair["actions"]
        ]

        expected_actors = {
            identifier

            for identifier in simulation_state[
                "combatants"
            ]

            if identifier.startswith("enemy")
        }

        actors = {
            action["actor"]
            for action in actions
        }

        complete = (
            simulation_state["complete"]

            and actors == expected_actors

            and len(actors) == len(actions)

            and all(
                action["supported"]
                for action in actions
            )
        )

        converted_pairs.append({
            "actions": actions,

            "category": pair["category"],

            "heuristic_score": pair[
                "heuristic_score"
            ],

            "supported": complete,

            "notes": list(
                pair.get("notes") or []
            ),
        })

    return converted_pairs
