"""Generate plausible opponent action combinations.

These are tactical hypotheses, not confirmed legal
opponent actions or calibrated selection probabilities.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_moves import (
    get_move_metadata,
)


MAX_ACTIONS_PER_OPPONENT = 8

MAX_OPPONENT_PAIRS = 16

SPREAD_TARGETS = {
    "ALL_ADJACENT",
    "ALL_ADJACENT_FOES",
}

SUPPORT_VALUES = {
    "protect": 35,
    "tailwind": 40,
    "trickroom": 40,
    "followme": 35,
    "ragepowder": 35,
    "spore": 45,
    "thunderwave": 30,
    "willowisp": 30,
    "taunt": 25,
    "encore": 30,
    "helpinghand": 25,
    "reflect": 25,
    "lightscreen": 25,
    "calmmind": 20,
    "nastyplot": 25,
    "recover": 25,
    "partingshot": 30,
    "haze": 20,
    "yawn": 25,
    "leechseed": 20,
    "toxic": 20,
}


def living_pokemon(pokemon):

    return (
        isinstance(pokemon, dict)
        and not pokemon.get("fainted")
        and pokemon.get(
            "current_hp_fraction", 1.0
        ) != 0
    )


def support_score(
    option,
    pokemon,
    observation,
):

    move = normalize(option["move"])

    score = SUPPORT_VALUES.get(move, 10)

    fields = {
        normalize(key)
        for key in (
            observation.get("fields") or {}
        )
    }

    conditions = {
        normalize(key)
        for key in (
            observation.get(
                "opponent_side_conditions"
            ) or {}
        )
    }

    hp = pokemon.get(
        "current_hp_fraction", 1.0
    )

    if hp is None:
        hp = 1.0

    if move == "protect":

        if hp < 0.35:

            score += 15

        if any(
            "consecutive" in note.lower()
            for note in option.get("notes", [])
        ):

            score -= 20

    elif move == "tailwind":

        if "tailwind" in conditions:

            score -= 35

        if "trickroom" in fields:

            score -= 15

    elif move == "trickroom":

        # Reversing existing Trick Room may be useful.
        # Retain this as a plausible response.
        if "trickroom" in fields:

            score -= 10

    elif move == "recover":

        score += 35 * (1 - hp)

        if hp >= 0.9:

            score -= 30

    elif move == "reflect":

        if "reflect" in conditions:

            score -= 30

    elif move == "lightscreen":

        if "lightscreen" in conditions:

            score -= 30

    return round(score, 2)


def build_opponent_actions(
    opponent_analysis,
    observation,
):

    opponents = {}

    for slot, pokemon in enumerate(
        observation.get(
            "opponent_active_pokemon"
        ) or []
    ):

        if living_pokemon(pokemon):

            opponents[pokemon["species"]] = {
                "slot": slot,
                "pokemon": pokemon,
            }

    actions = defaultdict(list)

    grouped_attacks = defaultdict(list)

    # --------------------------------------------
    # GROUP DAMAGE THREATS INTO ACTUAL ACTIONS
    # --------------------------------------------

    for threat in opponent_analysis.get(
        "attack_threats", []
    ):

        actor = threat["opponent"]

        if actor not in opponents:

            continue

        move = normalize(threat["move"])

        metadata = get_move_metadata(move)

        if metadata is None:

            continue

        target_type = metadata["target"]

        if target_type in SPREAD_TARGETS:

            # One spread move is one action,
            # even if only one target is vulnerable.
            key = (
                actor,
                move,
                "__spread__",
            )

        else:

            key = (
                actor,
                move,
                threat["target"],
            )

        grouped_attacks[key].append(threat)

    for key, threats in grouped_attacks.items():

        actor, move, target = key

        metadata = get_move_metadata(move)

        # Score spread attacks by their total
        # impact against both allied targets.
        score = sum(
            threat["threat_score"]
            for threat in threats
        )

        notes = []

        if metadata["target"] == "ALL_ADJACENT":

            score *= 0.8

            notes.append(
                "May also damage opposing teammate."
            )

        if any(
            threat.get("conditional_execution")
            for threat in threats
        ):

            notes.append(
                "Conditional move execution."
            )

        action = {
            "actor": actor,

            "slot": opponents[actor]["slot"],

            "type": "attack",

            "move": move,

            "target_type": metadata["target"],

            "targets": sorted({
                threat["target"]
                for threat in threats
            }),

            "priority": threats[0]["priority"],

            "speed": threats[0].get(
                "opponent_speed"
            ),

            "damage_threats": threats,

            "support_tags": [],

            "heuristic_score": round(score, 2),

            "notes": notes,
        }

        actions[actor].append(action)

    # --------------------------------------------
    # SUPPORT ACTIONS
    # --------------------------------------------

    for option in opponent_analysis.get(
        "support_options", []
    ):

        actor = option["opponent"]

        if actor not in opponents:

            continue

        move = normalize(option["move"])

        target_type = option["target_type"]

        if target_type == "NORMAL":

            target_sets = [
                [target]
                for target in option.get(
                    "possible_targets", []
                )
            ]

        elif target_type == "ADJACENT_ALLY":

            target_sets = [
                [other]

                for other in opponents

                if other != actor
            ]

        elif target_type == "SELF":

            target_sets = [[actor]]

        else:

            target_sets = [[]]

        for targets in target_sets:

            actions[actor].append({
                "actor": actor,

                "slot": opponents[actor]["slot"],

                "type": "support",

                "move": move,

                "target_type": target_type,

                "targets": targets,

                "priority": option["priority"],

                "speed": option.get(
                    "effective_speed"
                ),

                "damage_threats": [],

                "support_tags": option.get(
                    "tags", []
                ),

                "heuristic_score": support_score(
                    option,
                    opponents[actor]["pokemon"],
                    observation,
                ),

                "notes": option.get("notes", []),
            })

    # Include unsupported actors explicitly.
    for actor in opponents:

        if not actions[actor]:

            actions[actor].append({
                "actor": actor,
                "slot": opponents[actor]["slot"],
                "type": "unknown",
                "move": None,
                "target_type": None,
                "targets": [],
                "priority": None,
                "speed": None,
                "damage_threats": [],
                "support_tags": [],
                "heuristic_score": 0,
                "notes": [
                    "No modeled action available."
                ],
            })

    return dict(actions)


def shortlist_actions(
    actions,
    limit=MAX_ACTIONS_PER_OPPONENT,
):

    ranked = sorted(
        actions,

        key=lambda action: action[
            "heuristic_score"
        ],

        reverse=True,
    )

    selected = []

    def include(action):

        if (
            action not in selected
            and len(selected) < limit
        ):

            selected.append(action)

    # Preserve at least one strong attack
    # against each distinct target.
    targets = sorted({
        target

        for action in ranked

        if action["type"] == "attack"

        for target in action["targets"]
    })

    for target in targets:

        for action in ranked:

            if (
                action["type"] == "attack"
                and target in action["targets"]
            ):

                include(action)

                break

    # Preserve strategically important
    # defensive and disruptive alternatives.
    for move in [
        "protect",
        "fakeout",
        "tailwind",
        "trickroom",
        "followme",
        "ragepowder",
        "spore",
    ]:

        for action in ranked:

            if action["move"] == move:

                include(action)

                break

    # Fill remaining slots by heuristic score.
    for action in ranked:

        include(action)

    return selected


def score_opponent_pair(
    first,
    second,
):

    score = (
        first["heuristic_score"]
        + second["heuristic_score"]
    )

    moves = {
        first["move"],
        second["move"],
    }

    notes = []

    if (
        first["type"] == "attack"
        and second["type"] == "attack"
    ):

        common_targets = (
            set(first["targets"])
            & set(second["targets"])
        )

        if common_targets:

            score += 10

            notes.append(
                "Possible concentrated damage."
            )

    if (
        "fakeout" in moves
        and moves & {
            "tailwind",
            "trickroom",
        }
    ):

        score += 20

        notes.append(
            "Disruption plus speed control."
        )

    if (
        moves & {"followme", "ragepowder"}
        and moves & {
            "trickroom",
            "tailwind",
            "nastyplot",
            "calmmind",
        }
    ):

        score += 20

        notes.append(
            "Redirection plus setup."
        )

    if (
        first["move"] == second["move"]
        and first["move"] in {
            "tailwind",
            "trickroom",
            "reflect",
            "lightscreen",
        }
    ):

        score -= 40

        notes.append(
            "Potential duplicate setup."
        )

    return round(score, 2), notes


def classify_pair(actions):

    types = {
        action["type"]
        for action in actions
    }

    moves = {
        action["move"]
        for action in actions
    }

    if "unknown" in types:

        return "incomplete"

    if "protect" in moves:

        return "defensive"

    if moves & {"fakeout", "spore"}:

        return "disruption"

    if moves & {
        "tailwind",
        "trickroom",
        "followme",
        "ragepowder",
        "calmmind",
        "nastyplot",
    }:

        return "setup"

    if types == {"attack"}:

        targets = [
            set(action["targets"])
            for action in actions
        ]

        if (
            len(targets) == 2
            and targets[0] & targets[1]
        ):

            return "concentrated_attack"

        return "distributed_attack"

    return "mixed"


def generate_opponent_pairs(
    opponent_analysis,
    observation,
    action_limit=MAX_ACTIONS_PER_OPPONENT,
    pair_limit=MAX_OPPONENT_PAIRS,
):

    all_actions = build_opponent_actions(
        opponent_analysis,
        observation,
    )

    shortlists = {
        actor: shortlist_actions(
            actions,
            limit=action_limit,
        )

        for actor, actions in all_actions.items()
    }

    actors = sorted(
        shortlists,

        key=lambda actor: (
            shortlists[actor][0]["slot"]
        ),
    )

    pairs = []

    if not actors:

        return {
            "actions_by_actor": all_actions,
            "shortlisted_actions": shortlists,
            "pairs": [],
            "total_pairs": 0,
        }

    for selected in product(
        *(shortlists[actor] for actor in actors)
    ):

        if len(selected) == 2:

            score, notes = score_opponent_pair(
                selected[0],
                selected[1],
            )

        else:

            score = selected[0]["heuristic_score"]

            notes = []

        pairs.append({
            "actions": list(selected),

            "category": classify_pair(selected),

            "heuristic_score": score,

            "notes": notes,
        })

    ranked = sorted(
        pairs,

        key=lambda pair: pair["heuristic_score"],

        reverse=True,
    )

    # Keep response diversity. Do not select
    # only maximum-damage combinations.
    selected_pairs = []

    def include_best(predicate):

        if len(selected_pairs) >= pair_limit:
            return

        if any(
            predicate(pair)
            for pair in selected_pairs
        ):
            return

        for pair in ranked:

            if pair in selected_pairs:
                continue

            if predicate(pair):

                selected_pairs.append(pair)

                return

    # Preserve a response where each opponent
    # independently protects while its partner
    # attacks.

    for actor in actors:

        include_best(
            lambda pair, actor=actor: (

                any(
                    action["actor"] == actor

                    and action["move"] == "protect"

                    for action in pair["actions"]
                )

                and (

                    len(pair["actions"]) == 1

                    or any(
                        action["actor"] != actor

                        and action["type"] == "attack"

                        for action in pair["actions"]
                    )
                )
            )
        )

        # If a Protect + attack response is
        # unavailable, preserve any supported
        # Protect response for this opponent.

        include_best(
            lambda pair, actor=actor: any(

                action["actor"] == actor

                and action["move"] == "protect"

                for action in pair["actions"]
            )
        )

    # Preserve joint protection when both
    # opponents have a Protect hypothesis.

    include_best(
        lambda pair: (

            len(pair["actions"]) == 2

            and all(

                action["move"] == "protect"

                for action in pair["actions"]
            )
        )
    )

    # Preserve offensive alternatives.

    for category in (
        "concentrated_attack",
        "distributed_attack",
    ):

        include_best(
            lambda pair, category=category: (
                pair["category"] == category
            )
        )


    for category in [
        "concentrated_attack",
        "distributed_attack",
        "defensive",
        "disruption",
        "setup",
        "mixed",
        "incomplete",
    ]:

        include_best(
            lambda pair, category=category: (
                pair["category"] == category
            )
        )

    for pair in ranked:

        if len(selected_pairs) >= pair_limit:

            break

        if pair not in selected_pairs:

            selected_pairs.append(pair)

    return {
        "actions_by_actor": all_actions,

        "shortlisted_actions": shortlists,

        "pairs": selected_pairs,

        "total_pairs": len(pairs),

        "note": (
            "Opponent responses are heuristic "
            "hypotheses, not confirmed legal actions "
            "or calibrated selection probabilities."
        ),
    }
