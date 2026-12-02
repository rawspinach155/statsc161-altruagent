"""Mid-turn stat changes and secondary move effects.

These mechanics are approximate and intentionally
limited to supported competitive moves.
"""

from __future__ import annotations

from math import floor

from examples.llm.pokemon_stats import (
    normalize,
    stage_multiplier,
)


SELF_STAT_CHANGES = {
    "closecombat": {
        "def": -1,
        "spd": -1,
    },

    "headlongrush": {
        "def": -1,
        "spd": -1,
    },

    "dracometeor": {
        "spa": -2,
    },

    "overheat": {
        "spa": -2,
    },

    "scaleshot": {
        "spe": 1,
        "def": -1,
    },

    "makeitrain": {
        "spa": -1,
    },
}


TARGET_STAT_CHANGES = {
    "icywind": {
        "spe": (-1, 1.0),
    },

    "electroweb": {
        "spe": (-1, 1.0),
    },

    "moonblast": {
        "spa": (-1, 0.3),
    },

    "shadowball": {
        "spd": (-1, 0.2),
    },

    "bleakwindstorm": {
        "spe": (-1, 0.3),
    },
}


FLINCH_PROBABILITIES = {
    "fakeout": 1.0,
    "rockslide": 0.3,
    "waterfall": 0.2,
    "ironhead": 0.3,
    "airslash": 0.3,
}


STAT_DROP_IMMUNITIES = {
    "clearbody",
    "whitesmoke",
    "fullmetalbody",
}


SECONDARY_EFFECT_IMMUNITIES = {
    "shielddust",
}


def change_stat(
    pokemon,
    stat,
    amount,
    source,
    move,
    events,
    opposing=False,
):

    if pokemon["fainted"]:
        return False

    ability = normalize(
        pokemon.get("ability")
    )

    item = normalize(
        pokemon.get("item")
    )

    if ability == "contrary":
        amount = -amount

    if ability == "simple":
        amount *= 2

    if opposing and amount < 0:

        if (
            ability in STAT_DROP_IMMUNITIES

            or item == "clearamulet"

            or (
                stat == "atk"
                and ability == "hypercutter"
            )

            or (
                stat == "def"
                and ability == "bigpecks"
            )

            or (
                stat == "spe"
                and ability == "whitesmoke"
            )
        ):

            events.append({
                "actor": source["id"],
                "target": pokemon["id"],
                "move": move,
                "stat": stat,
                "event": "stat_drop_blocked",
            })

            return False

    boosts = pokemon.setdefault(
        "boosts", {}
    )

    before = int(
        boosts.get(stat, 0)
    )

    after = max(
        -6,
        min(6, before + amount),
    )

    if before == after:
        return False

    boosts[stat] = after

    if (
        stat == "spe"

        and pokemon.get("speed")
        is not None
    ):

        ratio = (
            stage_multiplier(after)
            / stage_multiplier(before)
        )

        pokemon["speed"] = max(
            1,
            floor(
                pokemon["speed"] * ratio
                + 1e-9
            ),
        )

    events.append({
        "actor": source["id"],
        "target": pokemon["id"],
        "move": move,
        "event": "stat_changed",
        "stat": stat,
        "before": before,
        "after": after,
    })

    # Defiant and Competitive trigger after
    # an opposing Pokemon lowers a stat.

    if opposing and after < before:

        if ability == "defiant":

            change_stat(
                pokemon,
                "atk",
                2,
                pokemon,
                "defiant",
                events,
            )

        elif ability == "competitive":

            change_stat(
                pokemon,
                "spa",
                2,
                pokemon,
                "competitive",
                events,
            )

    return True


def secondary_effects_blocked(target):

    return (
        normalize(
            target.get("ability")
        ) in SECONDARY_EFFECT_IMMUNITIES

        or normalize(
            target.get("item")
        ) == "covertcloak"
    )


def apply_target_effects(
    actor,
    target,
    move,
    actual_damage,
    rng,
    events,
):

    if actual_damage <= 0:
        return

    if target["fainted"]:
        return

    move = normalize(move)

    if secondary_effects_blocked(target):
        return

    for stat, effect in (
        TARGET_STAT_CHANGES.get(
            move, {}
        ).items()
    ):

        amount, probability = effect

        if actor.get("ability") == "serenegrace":

            probability = min(
                1.0,
                2 * probability,
            )

        if (
            probability >= 1.0
            or rng.random() < probability
        ):

            change_stat(
                target,
                stat,
                amount,
                actor,
                move,
                events,

                opposing=(
                    actor["side"]
                    != target["side"]
                ),
            )

    probability = FLINCH_PROBABILITIES.get(
        move, 0.0
    )

    if probability <= 0:
        return

    if target["acted"]:
        return

    if target.get("ability") == "innerfocus":
        return

    if actor.get("ability") == "serenegrace":

        probability = min(
            1.0,
            probability * 2,
        )

    if (
        probability >= 1.0

        or rng.random() < probability
    ):

        target["flinched"] = True

        events.append({
            "actor": actor["id"],
            "target": target["id"],
            "move": move,
            "event": "flinch",
        })


def apply_self_effects(
    actor,
    move,
    total_damage,
    events,
):

    if total_damage <= 0:
        return

    if actor["fainted"]:
        return

    for stat, amount in (
        SELF_STAT_CHANGES.get(
            normalize(move), {}
        ).items()
    ):

        change_stat(
            actor,
            stat,
            amount,
            actor,
            move,
            events,
            opposing=False,
        )


# ============================================================
# HP, ITEM, AND RECOIL EFFECTS
# ============================================================

RECOIL_MOVES = {
    "flareblitz": (1, 3),
    "woodhammer": (1, 3),
    "bravebird": (1, 3),
    "wildcharge": (1, 4),
    "doubleedge": (1, 3),
    "headsmash": (1, 2),
    "volttackle": (1, 3),
    "takedown": (1, 4),
}


MULTI_HIT_MOVES = {
    "surgingstrikes",
    "scaleshot",
    "iciclespear",
    "bulletseed",
    "rockblast",
    "pinmissile",
    "populationbomb",
    "tripleaxel",
    "triplekick",
    "doublehit",
    "dualwingbeat",
    "doubleironbash",
    "tachyoncutter",
    "twineedle",
    "bonemerang",
}


def apply_healing_berry(
    pokemon,
    events,
    combatants,
):

    if pokemon["fainted"]:
        return False

    if pokemon.get("item") != "sitrusberry":
        return False

    if pokemon["hp"] * 2 > pokemon["max_hp"]:
        return False

    # Unnerve prevents opposing berry consumption.

    if any(
        other["side"] != pokemon["side"]

        and not other["fainted"]

        and other.get("ability") in {
            "unnerve",
            "asoneglastrier",
            "asonespectrier",
        }

        for other in combatants.values()
    ):
        return False

    before = pokemon["hp"]

    healing = max(
        1,
        pokemon["max_hp"] // 4,
    )

    pokemon["hp"] = min(
        pokemon["max_hp"],
        before + healing,
    )

    pokemon["item"] = ""

    events.append({
        "actor": pokemon["id"],
        "event": "berry_consumed",
        "item": "sitrusberry",
        "healing": pokemon["hp"] - before,
        "hp_before": before,
        "hp_after": pokemon["hp"],
    })

    return True


def apply_item_removal(
    actor,
    target,
    move,
    actual_damage,
    events,
):

    if move != "knockoff":
        return

    if actual_damage <= 0:
        return

    item = target.get("item")

    if not item:
        return

    if item in {
        "unknown",
        "unknownitem",
    }:
        return

    if target.get("ability") == "stickyhold":
        return

    # Protect known special form-dependent items.

    protected_items = {
        "rustedsword",
        "rustedshield",
        "griseouscore",
        "adamantcrystal",
        "lustrousglobe",
        "wellspringmask",
        "hearthflamemask",
        "cornerstonemask",
    }

    if item in protected_items:
        return

    target["item"] = ""

    # Approximate immediate Speed changes for
    # supported Speed-modifying held items.

    if target.get("speed") is not None:

        if item == "choicescarf":

            target["speed"] = max(
                1,
                floor(target["speed"] / 1.5),
            )

        elif item in {
            "ironball",
            "machobrace",
        }:

            target["speed"] *= 2

    events.append({
        "actor": actor["id"],
        "target": target["id"],
        "move": move,
        "event": "item_removed",
        "item": item,
    })


def apply_damage_reactions(
    actor,
    target,
    move,
    actual_damage,
    events,
    combatants,
):

    if actual_damage <= 0:
        return

    if target["fainted"]:
        return

    move = normalize(move)

    if target.get("ability") == "stamina":

        if move in MULTI_HIT_MOVES:

            events.append({
                "actor": actor["id"],
                "target": target["id"],
                "move": move,
                "event": "approximate_multihit_stamina",
            })

        # Aggregate damage does not currently expose
        # the exact number of successful hits.

        change_stat(
            target,
            "def",
            1,
            target,
            "stamina",
            events,
        )

    # Berry activation can occur before Knock Off
    # removes the held item.

    apply_healing_berry(
        target,
        events,
        combatants,
    )

    apply_item_removal(
        actor,
        target,
        move,
        actual_damage,
        events,
    )


def apply_indirect_damage(
    pokemon,
    amount,
    reason,
    events,
):

    if pokemon["fainted"]:
        return

    if amount <= 0:
        return

    if pokemon.get("ability") == "magicguard":
        return

    before = pokemon["hp"]

    pokemon["hp"] = max(
        0,
        before - amount,
    )

    pokemon["fainted"] = (
        pokemon["hp"] == 0
    )

    events.append({
        "actor": pokemon["id"],
        "event": reason,
        "damage": before - pokemon["hp"],
        "hp_before": before,
        "hp_after": pokemon["hp"],
    })

    if pokemon["fainted"]:

        events.append({
            "actor": pokemon["id"],
            "target": pokemon["id"],
            "event": "knockout",
            "reason": reason,
        })


def apply_post_attack_hp_effects(
    actor,
    move,
    total_damage,
    events,
    combatants,
):

    if total_damage <= 0:
        return

    if actor["fainted"]:
        return

    move = normalize(move)

    if (
        move in RECOIL_MOVES

        and actor.get("ability") != "rockhead"
    ):

        numerator, denominator = RECOIL_MOVES[move]

        recoil = max(
            1,
            (
                2 * total_damage * numerator
                + denominator
            ) // (2 * denominator),
        )

        apply_indirect_damage(
            actor,
            recoil,
            "move_recoil",
            events,
        )

        apply_healing_berry(
            actor,
            events,
            combatants,
        )

    if actor["fainted"]:
        return

    if actor.get("item") == "lifeorb":

        apply_indirect_damage(
            actor,
            max(1, actor["max_hp"] // 10),
            "life_orb_recoil",
            events,
        )


# ============================================================
# SINGLE-HIT SURVIVAL EFFECTS
# ============================================================

def apply_single_hit_survival(
    actor,
    target,
    move,
    damage,
    events,
):

    damage = max(0, damage)

    if target["hp"] != target["max_hp"]:
        return damage

    if damage < target["hp"]:
        return damage

    if target.get("ability") == "sturdy":

        events.append({
            "actor": actor["id"],
            "target": target["id"],
            "move": move,
            "event": "sturdy_activated",
        })

        return max(
            0,
            target["hp"] - 1,
        )

    if target.get("item") == "focussash":

        target["item"] = ""

        events.append({
            "actor": actor["id"],
            "target": target["id"],
            "move": move,
            "event": "focus_sash_consumed",
        })

        return max(
            0,
            target["hp"] - 1,
        )

    return damage


# ============================================================
# PROTECT AND UNSEEN FIST
# ============================================================

# Explicitly supported contact moves.
# Unknown moves are not assumed to make contact.

CONTACT_MOVES = {
    "surgingstrikes",
    "wickedblow",
    "closecombat",
    "aquajet",
    "uturn",
    "suckerpunch",
    "waterfall",
    "flareblitz",
    "woodhammer",
    "bravebird",
    "wildcharge",
    "fakeout",
    "knockoff",
    "drainpunch",
    "machpunch",
    "bulletpunch",
    "ironhead",
    "headlongrush",
    "highhorsepower",
    "bodypress",
    "sacredsword",
    "leafblade",
    "playrough",
    "crunch",
    "thunderpunch",
    "icepunch",
    "firepunch",
    "extremespeed",
    "firstimpression",
    "kowtowcleave",
    "doubleedge",
    "headsmash",
    "volttackle",
    "takedown",
    "dragonclaw",
    "liquidation",
    "shadowclaw",
    "shadow sneak".replace(" ", ""),
}


def bypasses_protect(actor, move):

    if normalize(
        actor.get("ability")
    ) != "unseenfist":

        return False

    # Protective Pads and Punching Glove can
    # affect contact-related interactions.
    # Conservatively exclude Punching Glove
    # punching attacks until fully modeled.

    if normalize(
        actor.get("item")
    ) == "punchingglove":

        if normalize(move) in {
            "surgingstrikes",
            "wickedblow",
            "drainpunch",
            "machpunch",
            "bulletpunch",
            "thunderpunch",
            "icepunch",
            "firepunch",
        }:

            return False

    return normalize(move) in CONTACT_MOVES


def attack_blocked_by_protect(
    actor,
    target,
    move,
):

    return (
        target.get("protected", False)

        and not bypasses_protect(
            actor,
            move,
        )
    )
