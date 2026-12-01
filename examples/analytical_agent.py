
"""Competitive Pokemon agent with numerical gameplay analysis.

Extends the existing competitive agent while preserving
the Gemini provider, rate limiter, and action validation.
"""

from __future__ import annotations

from dataclasses import replace

from dotenv import load_dotenv

from examples.competitive_agent import LLMAgent
from examples.llm.providers import provider_from_env
from examples.llm.pokemon_strategy import (
    type_effectiveness,
    stab_multiplier,
    defensive_profile,
    team_defensive_profile,
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize(value):
    """Normalize Pokemon names, abilities and move IDs."""

    return "".join(
        c for c in str(value or "").lower()
        if c.isalnum()
    )


def get_types(pokemon):
    """Extract known Pokemon types."""

    if not isinstance(pokemon, dict):
        return []

    return [
        str(t).lower()
        for t in pokemon.get("types", [])
        if t
    ]


def is_alive(pokemon):

    return (
        isinstance(pokemon, dict)
        and bool(pokemon.get("species"))
        and not pokemon.get("fainted", False)
    )


def species_name(pokemon):

    return pokemon.get("species", "unknown")


# ============================================================
# STAT STAGE MODIFIERS
# ============================================================

def stage_multiplier(stage):
    """Standard Pokemon stat-stage multiplier."""

    stage = max(-6, min(6, int(stage or 0)))

    if stage >= 0:
        return (2 + stage) / 2

    return 2 / (2 - stage)


def stat_modifier(pokemon, stat):

    boosts = pokemon.get("boosts") or {}

    return stage_multiplier(boosts.get(stat, 0))


# ============================================================
# WEATHER MODIFIERS
# ============================================================

def weather_multiplier(move_type, weather):

    move_type = str(move_type).lower()

    conditions = {
        normalize(key)
        for key in (weather or {})
    }

    if conditions & {"sunnyday", "desolateland"}:

        if move_type == "fire":
            return 1.5

        if move_type == "water":
            return 0.5

    if conditions & {"raindance", "primordialsea"}:

        if move_type == "water":
            return 1.5

        if move_type == "fire":
            return 0.5

    return 1.0


# ============================================================
# MOVE TYPE AND POWER
# ============================================================

def effective_move_properties(move, attacker):
    """Account for selected known move mechanics."""

    move_type = str(move.get("type", "")).lower()

    power = float(move.get("base_power") or 0)

    move_id = normalize(move.get("id"))
    ability = normalize(attacker.get("ability"))

    hp_fraction = attacker.get(
        "current_hp_fraction", 1.0
    )

    if hp_fraction is None:
        hp_fraction = 1.0

    # Eruption and Water Spout lose power with HP.
    if move_id in {"eruption", "waterspout"}:

        power = max(
            1,
            int(150 * hp_fraction)
        )

    # Pixilate converts Normal moves to Fairy.
    if (
        ability == "pixilate"
        and move_type == "normal"
        and power > 0
    ):
        move_type = "fairy"
        power *= 1.2

    # Other known type-conversion abilities.
    conversions = {
        "aerilate": "flying",
        "refrigerate": "ice",
        "galvanize": "electric",
    }

    if (
        ability in conversions
        and move_type == "normal"
        and power > 0
    ):
        move_type = conversions[ability]
        power *= 1.2

    return move_type, power


# ============================================================
# ABILITY-BASED IMMUNITIES
# ============================================================

def ability_immunity(move_type, defender):

    ability = normalize(defender.get("ability"))

    immunities = {
        "levitate": {"ground"},
        "flashfire": {"fire"},
        "wellbakedbody": {"fire"},
        "waterabsorb": {"water"},
        "stormdrain": {"water"},
        "dryskin": {"water"},
        "voltabsorb": {"electric"},
        "lightningrod": {"electric"},
        "motordrive": {"electric"},
        "sapsipper": {"grass"},
        "eartheater": {"ground"},
    }

    return move_type in immunities.get(
        ability, set()
    )


# ============================================================
# OFFENSIVE SCORING
# ============================================================

def estimate_attack(
    attacker,
    defender,
    move,
    observation,
    spread=False,
):
    """Calculate an approximate relative offensive score.

    This is NOT an exact HP damage calculation.
    """

    attacker_types = get_types(attacker)
    defender_types = get_types(defender)

    if not attacker_types or not defender_types:
        return None

    move_type, power = effective_move_properties(
        move,
        attacker,
    )

    category = str(
        move.get("category", "")
    ).lower()

    if (
        power <= 0
        or category not in {"physical", "special"}
    ):
        return None

    # The observation may not fully describe Tera typing.
    # Avoid presenting potentially incorrect multipliers.
    if (
        attacker.get("is_terastallized")
        or defender.get("is_terastallized")
    ):
        return None

    try:

        effectiveness = type_effectiveness(
            move_type,
            defender_types,
        )

        stab = stab_multiplier(
            move_type,
            attacker_types,
        )

    except ValueError:
        return None

    if ability_immunity(move_type, defender):
        effectiveness = 0.0

    weather = weather_multiplier(
        move_type,
        observation.get("weather"),
    )

    attack_stat = (
        "atk" if category == "physical" else "spa"
    )

    defense_stat = (
        "def" if category == "physical" else "spd"
    )

    # Use base stats as proxies for actual battle stats.
    attack_base = (
        attacker.get("base_stats") or {}
    ).get(attack_stat)

    defense_base = (
        defender.get("base_stats") or {}
    ).get(defense_stat)

    if not attack_base or not defense_base:
        stat_ratio = 1.0

    else:

        effective_attack = (
            attack_base
            * stat_modifier(attacker, attack_stat)
        )

        effective_defense = (
            defense_base
            * stat_modifier(defender, defense_stat)
        )

        stat_ratio = (
            effective_attack
            / max(effective_defense, 1)
        )

    accuracy = move.get("accuracy", 1.0)

    if (
        isinstance(accuracy, bool)
        or not isinstance(accuracy, (int, float))
    ):
        accuracy = 1.0

    if accuracy > 1:
        accuracy /= 100

    accuracy = max(0, min(1, accuracy))

    spread_modifier = 0.75 if spread else 1.0

    burn_modifier = 1.0

    if (
        category == "physical"
        and normalize(attacker.get("status"))
        in {"brn", "burn"}
        and normalize(attacker.get("ability"))
        != "guts"
        and normalize(move.get("id")) != "facade"
    ):
        burn_modifier = 0.5

    score = (
        power
        * effectiveness
        * stab
        * weather
        * stat_ratio
        * accuracy
        * spread_modifier
        * burn_modifier
    )

    return {
        "target": species_name(defender),
        "move_type": move_type,
        "base_power": round(power, 2),
        "type_effectiveness": effectiveness,
        "stab": stab,
        "weather_modifier": weather,
        "stat_ratio": round(stat_ratio, 3),
        "accuracy": accuracy,
        "spread_modifier": spread_modifier,
        "burn_modifier": burn_modifier,
        "offensive_score": round(score, 2),
        "target_hp_fraction": defender.get(
            "current_hp_fraction"
        ),
    }


# ============================================================
# BATTLE OBSERVATION ANALYSIS
# ============================================================

def analyze_battle(observation):

    allies = observation.get(
        "active_pokemon"
    ) or []

    opponents = observation.get(
        "opponent_active_pokemon"
    ) or []

    available_moves = observation.get(
        "available_moves"
    ) or []

    slot_analysis = []

    for slot, attacker in enumerate(allies):

        if not is_alive(attacker):
            continue

        if slot >= len(available_moves):
            continue

        moves = available_moves[slot] or []

        other_allies = [
            p for index, p in enumerate(allies)
            if index != slot and is_alive(p)
        ]

        live_opponents = [
            p for p in opponents
            if is_alive(p)
        ]

        analyzed_moves = []

        for move in moves:

            if not isinstance(move, dict):
                continue

            move_id = move.get("id")

            category = str(
                move.get("category", "")
            ).lower()

            targeting = str(
                move.get("target", "")
            ).upper()

            entry = {
                "move_id": move_id,
                "category": category,
                "priority": move.get("priority", 0),
                "legal_targets": move.get("targets"),
            }

            # Support moves are evaluated by Gemini.
            if category == "status":

                entry["note"] = (
                    "Support/status move; evaluate "
                    "strategic utility separately."
                )

                analyzed_moves.append(entry)
                continue

            # Spread moves targeting opponents only.
            hits_all_foes = (
                targeting == "ALL_ADJACENT_FOES"
            )

            # Spread moves that also hit teammates.
            hits_all_adjacent = (
                targeting == "ALL_ADJACENT"
            )

            if hits_all_foes or hits_all_adjacent:

                affected = list(live_opponents)

                if hits_all_adjacent:
                    affected += other_allies

                spread = len(affected) > 1

                enemy_scores = []

                for enemy in live_opponents:

                    result = estimate_attack(
                        attacker,
                        enemy,
                        move,
                        observation,
                        spread=spread,
                    )

                    if result is not None:
                        enemy_scores.append(result)

                entry["opponent_effects"] = enemy_scores

                if hits_all_adjacent:

                    ally_scores = []

                    for ally in other_allies:

                        result = estimate_attack(
                            attacker,
                            ally,
                            move,
                            observation,
                            spread=spread,
                        )

                        if result is not None:
                            ally_scores.append(result)

                    entry["friendly_fire"] = ally_scores

                    if any(
                        result["offensive_score"] > 0
                        for result in ally_scores
                    ):
                        entry["warning"] = (
                            "This move can damage your "
                            "teammate. Coordinate Protect "
                            "or a safe switch if needed."
                        )

            else:

                target_scores = []

                # Use the server's named target mapping
                # rather than guessing numeric positions.
                for target in (
                    move.get("target_options") or []
                ):

                    if target.get("side") != "opponent":
                        continue

                    target_species = normalize(
                        target.get("species")
                    )

                    enemy = next(
                        (
                            p for p in live_opponents
                            if normalize(p.get("species"))
                            == target_species
                        ),
                        None,
                    )

                    if enemy is None:
                        continue

                    result = estimate_attack(
                        attacker,
                        enemy,
                        move,
                        observation,
                    )

                    if result is not None:

                        result["target_id"] = (
                            target.get("target")
                        )

                        target_scores.append(result)

                entry["opponent_effects"] = target_scores

            analyzed_moves.append(entry)

        slot_analysis.append({
            "slot": slot,
            "species": species_name(attacker),
            "hp_fraction": attacker.get(
                "current_hp_fraction"
            ),
            "status": attacker.get("status"),
            "boosts": attacker.get("boosts"),
            "moves": analyzed_moves,
        })

    return {
        "turn": observation.get("turn"),
        "weather": observation.get("weather"),
        "fields": observation.get("fields"),
        "clock": observation.get("clock"),
        "slots": slot_analysis,
    }


# ============================================================
# TEAM PREVIEW ANALYSIS
# ============================================================

def analyze_team_preview(observation):

    roster = observation.get("your_roster") or []

    opponents = (
        observation.get("opponent_roster") or []
    )

    matchup_analysis = []

    for pokemon in roster:

        types = get_types(pokemon)

        if not types:
            continue

        matchups = []

        for opponent in opponents:

            enemy_types = get_types(opponent)

            if not enemy_types:
                continue

            try:

                # Potential STAB coverage by Pokemon
                # type, not confirmed available moves.
                offensive = {
                    t: type_effectiveness(
                        t,
                        enemy_types,
                    )
                    for t in types
                }

                defensive = {
                    t: type_effectiveness(
                        t,
                        types,
                    )
                    for t in enemy_types
                }

            except ValueError:
                continue

            matchups.append({
                "opponent": species_name(opponent),
                "potential_stab_coverage": offensive,
                "potential_incoming_stab": defensive,
            })

        try:
            profile = defensive_profile(types)

        except ValueError:
            continue

        matchup_analysis.append({
            "species": species_name(pokemon),
            "weaknesses": profile["weaknesses"],
            "immunities": profile["immunities"],
            "matchups": matchups,
        })

    team = {
        species_name(p): get_types(p)
        for p in roster
        if get_types(p)
    }

    try:

        coverage = team_defensive_profile(team)

        uncovered = list(
            coverage["uncovered_weaknesses"]
        )

    except ValueError:
        uncovered = []

    return {
        "individual_matchups": matchup_analysis,
        "roster_uncovered_weaknesses": uncovered,
        "note": (
            "Type-based potential matchups only. "
            "Actual moves, abilities, speed control "
            "and team synergy must also be considered."
        ),
    }


# ============================================================
# DRAFT ANALYSIS
# ============================================================

def analyze_draft(observation):

    cards = observation.get(
        "available_cards"
    ) or []

    candidates = []

    speed_control_moves = {
        "tailwind",
        "trickroom",
        "icywind",
        "electroweb",
        "thunderwave",
    }

    disruption_moves = {
        "fakeout",
        "taunt",
        "encore",
        "spore",
        "partingshot",
        "yawn",
    }

    support_moves = {
        "followme",
        "ragepowder",
        "helpinghand",
        "reflect",
        "lightscreen",
    }

    for card in cards:

        moves = {
            normalize(m)
            for m in card.get("moves", [])
        }

        candidates.append({
            "card_id": card.get("card_id"),
            "species": card.get("species"),
            "ability": card.get("ability"),
            "item": card.get("item"),
            "speed_control": sorted(
                moves & speed_control_moves
            ),
            "disruption": sorted(
                moves & disruption_moves
            ),
            "support": sorted(
                moves & support_moves
            ),
        })

    return {
        "pick_number": observation.get("pick_number"),
        "candidates": candidates,
        "note": (
            "Draft cards provide moves and abilities "
            "but not explicit Pokemon types or base "
            "stats. Do not treat inferred stats as "
            "server-confirmed information."
        ),
    }


# ============================================================
# LEGAL TARGET CORRECTION
# ============================================================

def repair_missing_targets(answer, state):
    """Correct a missing target only when zero is
    the sole legal target for the selected move.
    """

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
        key=lambda s: s.get("slot", 0),
    )

    repaired = dict(answer)

    for number, slot in enumerate(slots):

        key = f"slot_{number}"

        selection = repaired.get(key)

        if not isinstance(selection, dict):
            continue

        option_index = selection.get("option")

        options = slot.get("options") or []

        if (
            not isinstance(option_index, int)
            or isinstance(option_index, bool)
            or not 0 <= option_index < len(options)
        ):
            continue

        option = options[option_index]

        if (
            option.get("type") == "move"
            and option.get("targets") == [0]
            and selection.get("target") is None
        ):

            repaired[key] = {
                **selection,
                "target": 0,
            }

    return repaired


# ============================================================
# ANALYTICAL LLM AGENT
# ============================================================

ANALYSIS_INSTRUCTIONS = """
Use the numerical analysis as supporting evidence,
not as an automatic decision policy.

Important:
- Offensive scores are relative estimates, not exact
  damage or knockout probabilities.
- Never use a score alone to select an action.
- Consider support, speed control, positioning,
  status conditions, abilities and possible switches.
- Avoid attacks with zero estimated effectiveness
  unless a known mechanic overrides the immunity.
- Coordinate both active Pokemon's actions.
- Pay attention to friendly-fire warnings.
- Protect can shield a teammate from allied spread
  damage, but do not assume Protect always succeeds.
- A legal target of 0 must be written as the integer 0.
- Select only options permitted by the server.
- Do not assume hidden opponent moves or items.
- Base stat ratios are approximations of actual stats.
- Consider remaining HP and battle clock.
"""


class AnalyticalAgent(LLMAgent):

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

        analysis = {}

        try:

            if state.phase == "draft":

                analysis = analyze_draft(
                    observation
                )

            elif state.phase == "team_preview":

                analysis = analyze_team_preview(
                    observation
                )

            elif state.phase == "moving":

                analysis = analyze_battle(
                    observation
                )

        except (ValueError, TypeError, KeyError) as exc:

            self._log(
                "[analysis] Skipping calculations: "
                f"{type(exc).__name__}"
            )

        # Preserve the existing schema and legal
        # action validation.
        original_build = choice.build

        def validated_build(answer):

            repaired = repair_missing_targets(
                answer,
                state,
            )

            return original_build(repaired)

        enriched_choice = replace(
            choice,
            prompt={
                **choice.prompt,
                "numerical_analysis": analysis,
                "analysis_instructions": (
                    ANALYSIS_INSTRUCTIONS
                ),
            },
            build=validated_build,
        )

        self._log(
            "[analysis] Added numerical context "
            f"for phase: {state.phase}"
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

    return AnalyticalAgent(
        provider_from_env()
    )
