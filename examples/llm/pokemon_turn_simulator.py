"""Approximate sequential Pokemon doubles turn simulator.

Initial implementation supports:
- Priority and speed ordering
- Trick Room
- Protect
- Fake Out
- Weighted damage distributions
- Knockout and flinch interruptions

This is not a complete Pokemon Showdown simulator.
"""

from __future__ import annotations

from examples.llm.pokemon_battle_effects import (
    apply_target_effects,
    apply_self_effects,
    apply_damage_reactions,
    apply_post_attack_hp_effects,
    apply_single_hit_survival,
    attack_blocked_by_protect,
    bypasses_protect,
)


from copy import deepcopy
from random import Random
from statistics import mean
from collections import Counter

from examples.llm.pokemon_stats import normalize

from examples.llm.pokemon_joint import (
    attack_distribution,
)


# ============================================================
# SIMULATION CONFIGURATION
# ============================================================

DEFAULT_SIMULATIONS = 64

FLINCH_IMMUNITIES = {
    "innerfocus",
    "shielddust",
}


# ============================================================
# BATTLE STATE
# ============================================================

def create_combatant(
    identifier,
    side,
    hp,
    max_hp,
    speed=None,
    ability=None,
    item=None,
):

    if side not in {"ally", "opponent"}:

        raise ValueError("Invalid battle side")

    if not 0 <= hp <= max_hp or max_hp <= 0:

        raise ValueError("Invalid HP values")

    return {
        "id": identifier,

        "side": side,

        "hp": hp,

        "max_hp": max_hp,

        "speed": speed,

        "ability": normalize(ability),

        "item": normalize(item),

        "protected": False,

        "taunted": False,

        "types": [],

        "boosts": {
            "atk": 0,
            "def": 0,
            "spa": 0,
            "spd": 0,
            "spe": 0,
            "accuracy": 0,
            "evasion": 0,
        },

        "status": None,

        "original_observation": None,

        "flinched": False,

        "acted": False,

        "fainted": hp == 0,
    }


# ============================================================
# EXECUTION ORDER
# ============================================================

def order_actions(
    actions,
    combatants,
    rng,
    trick_room=False,
):

    def order_key(action):

        actor = combatants[
            action["actor"]
        ]

        priority = action.get("priority")

        if priority is None:

            raise ValueError(
                "Unknown action priority"
            )

        speed = actor.get("speed")

        if speed is None:

            raise ValueError(
                "Unknown actor speed"
            )

        return (
            priority,

            -speed if trick_room else speed,

            rng.random(),
        )

    return sorted(
        actions,
        key=order_key,
        reverse=True,
    )


# ============================================================
# DAMAGE SAMPLING
# ============================================================

def sample_damage(result, rng):

    distribution = attack_distribution(
        result
    )

    outcomes = list(distribution)

    probabilities = [
        distribution[outcome]

        for outcome in outcomes
    ]

    return rng.choices(
        outcomes,
        weights=probabilities,
        k=1,
    )[0]


# ============================================================
# ACTION EXECUTION
# ============================================================

def execute_action(
    action,
    combatants,
    rng,
    events,
    field=None,
    damage_estimator=None,
):

    if field is None:

        field = {
            "trick_room": False,
            "tailwind_sides": set(),
        }

    actor = combatants[
        action["actor"]
    ]

    move = normalize(
        action.get("move")
    )

    if actor["fainted"]:

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "interrupted_by_ko",
        })

        return

    if actor["flinched"]:

        actor["acted"] = True

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "interrupted_by_flinch",
        })

        return

    actor["acted"] = True

    # --------------------------------------------
    # V7 DYNAMIC EXECUTION
    # --------------------------------------------

    if (
        actor.get("taunted")
        and action["type"] == "support"
    ):

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "blocked_by_taunt",
        })

        return

    if move == "tailwind":

        side = actor["side"]

        if side in field["tailwind_sides"]:

            events.append({
                "actor": actor["id"],
                "move": move,
                "event": "tailwind_already_active",
            })

            return

        field["tailwind_sides"].add(side)

        for teammate in combatants.values():

            if (
                teammate["side"] == side
                and teammate["speed"] is not None
                and not teammate["fainted"]
            ):

                teammate["speed"] *= 2

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "tailwind_activated",
        })

        return

    if move == "trickroom":

        field["trick_room"] = (
            not field["trick_room"]
        )

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "trick_room_toggled",
        })

        return

    if move == "taunt":

        for target_id in action.get(
            "support_targets", []
        ):

            target = combatants[target_id]

            if target["fainted"]:

                continue

            if target["protected"]:

                events.append({
                    "actor": actor["id"],
                    "move": move,
                    "target": target_id,
                    "event": "blocked_by_protect",
                })

                continue

            if target["ability"] in {
                "oblivious",
                "aromaveil",
            }:

                continue

            if (
                actor["ability"] == "prankster"
                and actor["side"] != target["side"]
                and "dark" in target.get("types", [])
            ):

                continue

            if target["item"] == "mentalherb":

                target["item"] = ""

                events.append({
                    "actor": actor["id"],
                    "target": target_id,
                    "move": move,
                    "event": "mental_herb_consumed",
                })

                continue

            if rng.random() >= action.get(
                "success_probability", 1.0
            ):

                continue

            target["taunted"] = True

            events.append({
                "actor": actor["id"],
                "target": target_id,
                "move": move,
                "event": "taunt_applied",
            })

        return

    # --------------------------------------------
    # PROTECT
    # --------------------------------------------

    if move == "protect":

        probability = action.get(
            "success_probability",
            1.0,
        )

        actor["protected"] = (
            rng.random() < probability
        )

        events.append({
            "actor": actor["id"],

            "move": move,

            "event": (
                "protect_success"
                if actor["protected"]
                else "protect_failed"
            ),
        })

        return

    # --------------------------------------------
    # UNSUPPORTED ACTIONS
    # --------------------------------------------

    if action["type"] != "attack":

        events.append({
            "actor": actor["id"],
            "move": move,
            "event": "unmodeled_action",
        })

        return

    # --------------------------------------------
    # ATTACK TARGETS
    # --------------------------------------------

    # V7 AUTOMATIC RETARGETING
    damage_targets = dict(
        action.get("damage_by_target") or {}
    )

    if (
        action.get("can_retarget")
        and len(damage_targets) == 1
    ):

        original_target = next(
            iter(damage_targets)
        )

        original = combatants[original_target]

        if (
            original["fainted"]
            and original["side"] != actor["side"]
        ):

            alternatives = [
                identifier

                for identifier in (
                    action.get(
                        "retarget_damage_by_target"
                    ) or {}
                )

                if identifier in combatants

                and not combatants[
                    identifier
                ]["fainted"]

                and combatants[
                    identifier
                ]["side"] != actor["side"]
            ]

            if alternatives:

                replacement = rng.choice(
                    alternatives
                )

                damage_targets = {
                    replacement: action[
                        "retarget_damage_by_target"
                    ][replacement]
                }

                events.append({
                    "actor": actor["id"],
                    "move": move,
                    "original_target": original_target,
                    "target": replacement,
                    "event": "automatic_retarget",
                })

            else:

                living_enemies = [
                    identifier

                    for identifier, pokemon
                    in combatants.items()

                    if pokemon["side"] != actor["side"]

                    and not pokemon["fainted"]
                ]

                if living_enemies:

                    events.append({
                        "actor": actor["id"],
                        "move": move,
                        "event": "unmodeled_retarget",
                    })

    # V7 DYNAMIC DAMAGE EXECUTION

    # Compute all recipient predictions before applying
    # any damage from this action. This preserves the
    # spread modifier throughout a single attack.

    if damage_estimator is not None:

        updated_predictions = {}

        for target_id, static_prediction in (
            damage_targets.items()
        ):

            target = combatants[target_id]

            if (
                target["fainted"]
                or attack_blocked_by_protect(
                    actor,
                    target,
                    move,
                )
            ):

                updated_predictions[
                    target_id
                ] = static_prediction

                continue

            prediction = damage_estimator.calculate(
                action,
                target_id,
                combatants,
                field,
            )

            if prediction is None:

                updated_predictions[
                    target_id
                ] = static_prediction

                events.append({
                    "actor": actor["id"],
                    "move": move,
                    "target": target_id,
                    "event": "dynamic_damage_fallback",
                })

                continue

            updated_predictions[
                target_id
            ] = prediction

            events.append({
                "actor": actor["id"],
                "move": move,
                "target": target_id,
                "event": "dynamic_damage_recalculated",
            })

        damage_targets = updated_predictions

    # V7 BATTLE EFFECTS

    total_damage = 0

    for target_id, prediction in (
        damage_targets.items()
    ):

        target = combatants[target_id]

        if target["fainted"]:

            events.append({
                "actor": actor["id"],
                "move": move,
                "target": target_id,
                "event": "target_already_fainted",
            })

            continue

        # V7 UNSEEN FIST

        if (
            target["protected"]

            and bypasses_protect(
                actor,
                move,
            )
        ):

            events.append({
                "actor": actor["id"],
                "target": target_id,
                "move": move,
                "event": "protect_bypassed",
            })

        if attack_blocked_by_protect(
            actor,
            target,
            move,
        ):

            events.append({
                "actor": actor["id"],
                "move": move,
                "target": target_id,
                "event": "blocked_by_protect",
            })

            continue

        # V7 SURVIVAL EFFECTS

        uncapped = prediction.get(
            "uncapped_damage_rolls"
        )

        if uncapped is not None:

            raw_prediction = {
                **prediction,
                "damage_rolls": uncapped,
            }

            raw_prediction.pop(
                "damage_distribution_given_hit",
                None,
            )

            damage = sample_damage(
                raw_prediction,
                rng,
            )

            damage = apply_single_hit_survival(
                actor,
                target,
                move,
                damage,
                events,
            )

        else:

            damage = sample_damage(
                prediction,
                rng,
            )

            if (
                target.get("item") == "focussash"

                and target["hp"] == target["max_hp"]

                and damage > 0

                and damage >= target["hp"] - 1
            ):

                events.append({
                    "actor": actor["id"],
                    "target": target["id"],
                    "move": move,
                    "event": "uncertain_sash_consumption",
                })

        hp_before = target["hp"]

        actual_damage = min(
            target["hp"],
            max(0, damage),
        )

        target["hp"] -= actual_damage

        total_damage += actual_damage

        target["fainted"] = (
            target["hp"] <= 0
        )

        events.append({
            "actor": actor["id"],
            "move": move,
            "target": target_id,
            "event": "damage",
            "damage": actual_damage,
            "hp_before": hp_before,
            "hp_after": target["hp"],
        })

        if target["fainted"]:

            events.append({
                "actor": actor["id"],
                "target": target_id,
                "move": move,
                "event": "knockout",
            })

            continue

        # V7 HP AND ITEM EFFECTS

        apply_damage_reactions(
            actor,
            target,
            move,
            actual_damage,
            events,
            combatants,
        )

        apply_target_effects(
            actor,
            target,
            move,
            actual_damage,
            rng,
            events,
        )

    # Apply self-stat changes once per successful
    # move, even if multiple targets were damaged.

    apply_self_effects(
        actor,
        move,
        total_damage,
        events,
    )

    apply_post_attack_hp_effects(
        actor,
        move,
        total_damage,
        events,
        combatants,
    )


# ============================================================
# SIMULATE ONE TURN
# ============================================================

def simulate_turn(
    combatants,
    actions,
    *,
    seed=0,
    trick_room=False,
    tailwind_sides=None,
    damage_estimator=None,
):

    state = deepcopy(combatants)

    rng = Random(seed)

    events = []

    actors = [
        action["actor"]

        for action in actions
    ]

    if len(actors) != len(set(actors)):

        raise ValueError(
            "Multiple actions for one actor"
        )

    field = {
        "trick_room": trick_room,
        "tailwind_sides": set(
            tailwind_sides or []
        ),
    }

    remaining = list(actions)

    ordered = []

    while remaining:

        # Recompute execution order using current
        # Speed and field conditions.
        action = order_actions(
            remaining,
            state,
            rng,
            trick_room=field["trick_room"],
        )[0]

        remaining.remove(action)

        ordered.append(action)

        execute_action(
            action,
            state,
            rng,
            events,
            field=field,
            damage_estimator=damage_estimator,
        )

    summary = evaluate_outcome(
        combatants,
        state,
    )

    return {
        "combatants": state,

        "field": {
            "trick_room": field["trick_room"],

            "tailwind_sides": sorted(
                field["tailwind_sides"]
            ),
        },

        "events": events,

        "execution_order": [
            action["actor"]

            for action in ordered
        ],

        **summary,
    }


# ============================================================
# OUTCOME EVALUATION
# ============================================================

def evaluate_outcome(initial, final):

    hp_loss = {
        "ally": 0.0,
        "opponent": 0.0,
    }

    knockouts = {
        "ally": 0,
        "opponent": 0,
    }

    for identifier, before in initial.items():

        after = final[identifier]

        side = before["side"]

        hp_loss[side] += (
            before["hp"] - after["hp"]
        ) / before["max_hp"]

        if (
            before["hp"] > 0
            and after["hp"] == 0
        ):

            knockouts[side] += 1

    hp_advantage = (
        hp_loss["opponent"]
        - hp_loss["ally"]
    )

    knockout_advantage = (
        knockouts["opponent"]
        - knockouts["ally"]
    )

    # Initial heuristic objective.
    # These weights will be benchmarked later.
    score = (
        100 * hp_advantage
        + 80 * knockout_advantage
    )

    return {
        "ally_hp_loss": hp_loss["ally"],

        "opponent_hp_loss": hp_loss["opponent"],

        "ally_knockouts": knockouts["ally"],

        "opponent_knockouts": (
            knockouts["opponent"]
        ),

        "hp_advantage": hp_advantage,

        "knockout_advantage": (
            knockout_advantage
        ),

        "score": score,
    }


# ============================================================
# MONTE CARLO EVALUATION
# ============================================================

def evaluate_turn(
    combatants,
    actions,
    *,
    simulations=DEFAULT_SIMULATIONS,
    seed=0,
    trick_room=False,
    tailwind_sides=None,
    damage_estimator=None,
    deadline=None,
):

    if simulations <= 0:

        raise ValueError(
            "Simulation count must be positive"
        )

    results = []

    event_counts = Counter()

    from time import perf_counter

    for trial in range(simulations):

        if (
            deadline is not None
            and perf_counter() >= deadline
        ):

            break

        result = simulate_turn(
            combatants,

            actions,

            seed=seed + trial,

            trick_room=trick_room,

            tailwind_sides=tailwind_sides,

            damage_estimator=damage_estimator,
        )

        results.append(result)

        for event in result["events"]:

            event_counts[
                event["event"]
            ] += 1

    completed = len(results)

    if completed == 0:

        return {
            "simulations": 0,
            "requested_simulations": simulations,
            "complete": False,
        }

    scores = [
        result["score"]

        for result in results
    ]

    return {
        "simulations": completed,
        "requested_simulations": simulations,
        "complete": completed == simulations,

        "mean_score": round(
            mean(scores), 3
        ),

        "minimum_score": round(
            min(scores), 3
        ),

        "maximum_score": round(
            max(scores), 3
        ),

        "mean_ally_hp_loss": round(
            mean(
                result["ally_hp_loss"]
                for result in results
            ),
            4,
        ),

        "mean_opponent_hp_loss": round(
            mean(
                result["opponent_hp_loss"]
                for result in results
            ),
            4,
        ),

        "expected_ally_knockouts": round(
            mean(
                result["ally_knockouts"]
                for result in results
            ),
            4,
        ),

        "expected_opponent_knockouts": round(
            mean(
                result["opponent_knockouts"]
                for result in results
            ),
            4,
        ),

        "probability_positive_score": round(
            sum(score > 0 for score in scores)
            / completed,
            4,
        ),

        "probability_negative_score": round(
            sum(score < 0 for score in scores)
            / completed,
            4,
        ),

        "mean_events_per_trial": {
            event: round(
                count / completed,
                4,
            )

            for event, count
            in event_counts.items()
        },
    }
