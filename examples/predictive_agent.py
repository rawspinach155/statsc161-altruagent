"""Predictive V6 Pokemon tournament candidate.

Extends AdvancedAgent with:
- Observed draft card memory
- Reconstructed Pokemon stats
- Approximate HP damage distributions
- Effective speed and dynamic item tracking
- Opponent move-specific threat analysis
- Conditional joint knockout probabilities
- Action-specific interruption warnings
- Diagnostic logging for unknown and unsupported moves

Gemini remains responsible for final decisions.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

from dotenv import load_dotenv

from examples.advanced_agent import AdvancedAgent
from examples.llm.providers import provider_from_env

from examples.llm.pokemon_stats import (
    DraftCardMemory,
    normalize,
)

from examples.llm.pokemon_damage import (
    analyze_damage_options,
)

from examples.llm.pokemon_dynamic import (
    DynamicBattleState,
    analyze_dynamic_speed,
)

from examples.llm.pokemon_moves import (
    effective_move_priority,
    get_move_metadata,
)

from examples.llm.pokemon_opponent import (
    analyze_opponent_threats,
    enriched_observation,
    probability_moves_first,
)

from examples.llm.pokemon_joint import (
    analyze_focus_fire,
)

from examples.analytical_agent import is_alive


# ============================================================
# CONFIGURATION
# ============================================================

MAX_ATTACK_OPTIONS_PER_SLOT = 8
MAX_THREATS_PER_TARGET = 5
MAX_INTERRUPTION_WARNINGS = 4
MAX_FOCUS_FIRE_PAIRS = 4


PREDICTIVE_STRATEGY = """
Use predictive_analysis together with the existing
advanced tactical analysis.

PREDICTIVE INFORMATION:
- Damage estimates use draft EVs, natures, levels,
  base stats and observed battle conditions.
- Unknown current items or abilities may be inferred
  from observed draft cards.
- Opponent actions are possibilities, not confirmed
  selected actions.
- KO probabilities are approximate and conditional
  on the move executing against the modeled target.

MOVE EXECUTION:
- Priority takes precedence over Speed.
- Trick Room reverses Speed order within a priority
  bracket, not the priority brackets themselves.
- A high offensive KO probability is not useful
  if the attacker faints or flinches before acting.
- Pay special attention to eligible opposing Fake Out.
- Consider Protect, switching or disruption when
  there are serious early knockout threats.
- Do not automatically Protect whenever a threat
  exists; evaluate the likely opponent decision
  and your teammate's contribution.

DAMAGE ALLOCATION:
- Coordinate both allied actions.
- Focus fire when combining attacks substantially
  increases knockout probability.
- Split damage when one attack is sufficient,
  especially if the other opponent remains healthy.
- Consider Protect, redirection and opponent switches.
- Do not treat excess damage estimates as guaranteed
  wasted damage; attacks may automatically retarget.
- Sucker Punch requires the target to select an
  eligible damaging move and not have acted yet.

LIMITATIONS:
- Predictions do not fully model multi-hit attacks,
  mid-turn stat changes, critical hits, redirection,
  sequential item consumption or all abilities.
- Unsupported estimates are not evidence of zero
  damage or zero threat.
- The numerical analysis is supporting evidence,
  not an automatic action policy.

Choose the strongest legal strategic action using
all available information. Preserve the existing
structured response format and legal option indices.
"""


# ============================================================
# COMPACT DAMAGE SUMMARIES
# ============================================================

def compact_damage(result):

    return {
        "slot": result["slot"],
        "attacker": result["attacker"],
        "move": result["move"],
        "target": result["defender"],

        "damage_range": [
            result["minimum_damage"],
            result["maximum_damage"],
        ],

        "target_hp": result["target_current_hp"],
        "target_max_hp": result["target_max_hp"],

        "conditional_ko": (
            result["estimated_ko_probability"]
        ),

        "expected_useful_damage": (
            result["expected_useful_damage"]
        ),

        "expected_excess_damage": (
            result["expected_excess_damage"]
        ),

        "priority": result["priority"],
        "accuracy": result["accuracy"],
        "spread": result["spread"],

        "conditional_move": (
            result["move"] == "suckerpunch"
        ),

        "notes": result.get("notes", []),
    }


def compact_threat(threat):

    return {
        "attacker": threat["opponent"],
        "target": threat["target"],
        "move": threat["move"],

        "damage_range": [
            threat["minimum_damage"],
            threat["maximum_damage"],
        ],

        "target_hp": threat["target_hp"],

        "conditional_ko": (
            threat["conditional_ko_probability"]
        ),

        "priority": threat["priority"],
        "attacker_speed": threat["opponent_speed"],
        "target_speed": threat["target_speed"],

        "before_normal_attack": (
            threat["moves_before_normal_attack"]
        ),

        "fake_out_flinch": (
            threat["fake_out_flinch_possible"]
        ),

        "conditional_move": (
            threat["conditional_execution"]
        ),

        "notes": threat.get("notes", []),
    }


def compact_focus_fire(result):

    return {
        "moves": [
            result["slot_0_move"],
            result["slot_1_move"],
        ],

        "pokemon": [
            result["slot_0_pokemon"],
            result["slot_1_pokemon"],
        ],

        "target": result["target"],

        "individual_ko": [
            result["slot_0_ko_probability"],
            result["slot_1_ko_probability"],
        ],

        "joint_conditional_ko": (
            result["ko_probability"]
        ),

        "additional_ko": (
            result["additional_ko_probability"]
        ),

        "expected_excess_damage": (
            result["expected_excess_damage"]
        ),
    }


# ============================================================
# ACTION-SPECIFIC INTERRUPTIONS
# ============================================================

def analyze_action_interruptions(
    observation,
    threat_analysis,
    speed_analysis,
):

    speeds = {
        (entry["opponent"], entry["species"]):
        entry["effective_speed"]

        for entry in speed_analysis[
            "estimated_equal_priority_order"
        ]
    }

    trick_room = speed_analysis[
        "trick_room_active"
    ]

    warnings = []

    allies = observation.get(
        "active_pokemon"
    ) or []

    available_moves = observation.get(
        "available_moves"
    ) or []

    for slot, pokemon in enumerate(allies):

        if not is_alive(pokemon):
            continue

        if slot >= len(available_moves):
            continue

        species = pokemon["species"]

        speed = speeds.get(
            (False, species)
        )

        relevant_threats = [
            threat

            for threat in threat_analysis[
                "attack_threats"
            ]

            if threat["target"] == species
        ]

        for move in available_moves[slot] or []:

            move_id = normalize(
                move.get("id")
            )

            priority = effective_move_priority(
                pokemon,
                move,
                observation,
            )

            # Protect is not evaluated like a
            # normal offensive action.
            if move_id in {
                "protect",
                "detect",
                "spikyshield",
                "kingsshield",
                "banefulbunker",
            }:

                continue

            risks = []

            for threat in relevant_threats:

                before = probability_moves_first(
                    threat["priority"],
                    threat["opponent_speed"],
                    priority,
                    speed,
                    trick_room,
                )

                if before is None or before <= 0:
                    continue

                early_ko = (
                    threat[
                        "conditional_ko_probability"
                    ] >= 0.5
                )

                flinch = threat[
                    "fake_out_flinch_possible"
                ]

                if not early_ko and not flinch:
                    continue

                risks.append({
                    "opponent": threat["opponent"],

                    "opposing_move": threat["move"],

                    "opposing_priority": (
                        threat["priority"]
                    ),

                    "order_probability": before,

                    "conditional_ko": (
                        threat[
                            "conditional_ko_probability"
                        ]
                    ),

                    "flinch_possible": flinch,

                    "conditional_opponent_move": (
                        threat[
                            "conditional_execution"
                        ]
                    ),
                })

            risks.sort(
                key=lambda risk: (
                    risk["conditional_ko"],
                    risk["order_probability"],
                    risk["flinch_possible"],
                ),
                reverse=True,
            )

            if risks:

                warnings.append({
                    "slot": slot,
                    "pokemon": species,
                    "selected_move": move_id,

                    "selected_move_priority": (
                        priority
                    ),

                    "early_threats": (
                        risks[:MAX_INTERRUPTION_WARNINGS]
                    ),
                })

    return warnings


# ============================================================
# MAIN PREDICTIVE ANALYSIS
# ============================================================

def build_predictive_analysis(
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

    damage = analyze_damage_options(
        observation,
        memory,
    )

    speed = analyze_dynamic_speed(
        observation,
        memory,
    )

    opponents = analyze_opponent_threats(
        observation,
        memory,
    )

    focus_fire = analyze_focus_fire(
        damage
    )

    interruptions = analyze_action_interruptions(
        observation,
        opponents,
        speed,
    )

    # ----------------------------------------
    # Compact allied attack predictions
    # ----------------------------------------

    attack_options = []

    for slot in (0, 1):

        options = [
            result
            for result in damage
            if result["slot"] == slot
        ]

        options.sort(
            key=lambda result: (
                result["estimated_ko_probability"],

                (
                    result["expected_useful_damage"]
                    / max(
                        1,
                        result["target_max_hp"],
                    )
                ),
            ),
            reverse=True,
        )

        attack_options.extend(
            compact_damage(result)

            for result in options[
                :MAX_ATTACK_OPTIONS_PER_SLOT
            ]
        )

    # ----------------------------------------
    # Compact incoming threats
    # ----------------------------------------

    incoming = []

    for ally in observation.get(
        "active_pokemon"
    ) or []:

        if not is_alive(ally):
            continue

        threats = [
            threat

            for threat in opponents[
                "attack_threats"
            ]

            if threat["target"]
            == ally["species"]
        ]

        # Prioritize early lethal threats and
        # Fake Out disruption over raw damage.
        threats.sort(
            key=lambda threat: (
                (
                    threat[
                        "moves_before_normal_attack"
                    ] == 1.0

                    and threat[
                        "conditional_ko_probability"
                    ] >= 0.5
                ),

                threat[
                    "fake_out_flinch_possible"
                ],

                threat["threat_score"],
            ),
            reverse=True,
        )

        incoming.extend(
            compact_threat(threat)

            for threat in threats[
                :MAX_THREATS_PER_TARGET
            ]
        )

    # ----------------------------------------
    # Compact speed estimates
    # ----------------------------------------

    speed_summary = [
        {
            "pokemon": result["species"],

            "side": (
                "opponent"
                if result["opponent"]
                else "ally"
            ),

            "effective_speed": (
                result["effective_speed"]
            ),

            "first_turn_on_field": (
                result["first_turn_on_field"]
            ),

            "current_item": result["item"],
            "ability": result["ability"],
            "modifiers": result["modifiers"],
        }

        for result in speed[
            "estimated_equal_priority_order"
        ]
    ]

    return {
        "draft_cards_remembered": len(
            memory.cards
        ),

        "ambiguous_species": sorted(
            memory.ambiguous_species
        ),

        "turn": observation.get("turn"),

        "trick_room_active": speed[
            "trick_room_active"
        ],

        "effective_speed_order": speed_summary,

        "allied_attack_predictions": (
            attack_options
        ),

        "incoming_threats": incoming,

        "action_interruption_warnings": (
            interruptions
        ),

        "opponent_support_options": [
            {
                "pokemon": option["opponent"],
                "move": option["move"],
                "priority": option["priority"],
                "tags": option["tags"],
                "notes": option["notes"],
            }

            for option in opponents[
                "support_options"
            ]
        ],

        "excluded_opponent_moves": opponents[
            "excluded_moves"
        ],

        "unsupported_opponent_cases": opponents[
            "unsupported_moves"
        ][:8],

        "useful_focus_fire": [
            compact_focus_fire(result)

            for result in focus_fire[
                "useful_focus_fire"
            ][:MAX_FOCUS_FIRE_PAIRS]
        ],

        "potentially_redundant_focus_fire": [
            compact_focus_fire(result)

            for result in focus_fire[
                "potentially_redundant_focus_fire"
            ][:MAX_FOCUS_FIRE_PAIRS]
        ],

        "joint_combinations_evaluated": (
            focus_fire["combinations_evaluated"]
        ),

        "prediction_note": (
            "Approximate conditional predictions. "
            "Opponent actions are alternatives, "
            "not simultaneous guaranteed actions. "
            "Unknown current attributes may be "
            "inferred from draft cards."
        ),
    }


# ============================================================
# PREDICTIVE V6 AGENT
# ============================================================

class PredictiveAgent(AdvancedAgent):

    def __init__(self, provider, **kwargs):

        super().__init__(
            provider,
            **kwargs,
        )

        self._draft_memory = DraftCardMemory()

        self._predictive_session = None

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

        started = perf_counter()

        analysis = None

        try:

            session = (
                state.raw.get("session_id"),
                context.seat_position,
            )

            if (
                session != self._predictive_session
            ):

                self._draft_memory.reset(
                    state.raw.get("session_id")
                )

                self._predictive_session = session

            self._draft_memory.ingest(
                state.raw
            )

            observation = (
                state.raw.get("observation") or {}
            )

            # ====================================
            # DRAFT PHASE
            # ====================================

            if state.phase == "draft":

                # Diagnostic logging:
                # Identify moves not yet covered
                # by the local move database.
                unknown_moves = sorted({
                    move

                    for card in (
                        self._draft_memory.cards.values()
                    )

                    for move in (
                        card.get("moves") or []
                    )

                    if get_move_metadata(move) is None
                })

                if unknown_moves:

                    self._log(
                        "[predictive] Unknown draft moves: "
                        + ", ".join(unknown_moves)
                    )

                self._log(
                    "[predictive] Draft memory: "
                    f"{len(self._draft_memory.cards)} "
                    "observed cards"
                )

            # ====================================
            # TEAM PREVIEW PHASE
            # ====================================

            elif state.phase == "team_preview":

                analysis = {
                    "draft_cards_remembered": len(
                        self._draft_memory.cards
                    ),

                    "own_roster_stats": {
                        pokemon["species"]:
                        self._draft_memory.get_stats(
                            pokemon
                        )

                        for pokemon in observation.get(
                            "your_roster"
                        ) or []
                    },

                    "opponent_roster_stats": {
                        pokemon["species"]:
                        self._draft_memory.get_stats(
                            pokemon
                        )

                        for pokemon in observation.get(
                            "opponent_roster"
                        ) or []
                    },

                    "note": (
                        "Reconstructed stats assume "
                        "observed draft configurations "
                        "and default unspecified IVs."
                    ),
                }

            # ====================================
            # BATTLE PHASE
            # ====================================

            elif state.phase == "moving":

                # Forced switches are not normal
                # attack-selection decisions.
                if not any(
                    observation.get("force_switch")
                    or []
                ):

                    analysis = (
                        build_predictive_analysis(
                            observation,
                            self._draft_memory,
                        )
                    )

                    # Diagnostic logging:
                    # Identify opponent attacks or
                    # mechanics we cannot estimate.
                    if analysis[
                        "unsupported_opponent_cases"
                    ]:

                        self._log(
                            "[predictive] "
                            "Unsupported opponent cases: "
                            f"{analysis['unsupported_opponent_cases']}"
                        )

                    self._log(
                        "[predictive] "
                        f"Turn {observation.get('turn')}: "
                        f"{len(analysis['allied_attack_predictions'])} "
                        "attack predictions, "
                        f"{len(analysis['incoming_threats'])} "
                        "incoming threats, "
                        f"{analysis['joint_combinations_evaluated']} "
                        "joint comparisons"
                    )

        except Exception as error:

            # Experimental analysis must not
            # prevent normal Advanced decisions.
            analysis = None

            self._log(
                "[predictive] Analysis unavailable: "
                f"{type(error).__name__}: {error}"
            )

        elapsed = perf_counter() - started

        self._log(
            "[predictive] "
            f"Analysis time={elapsed:.4f}s"
        )

        if analysis is not None:

            choice = replace(
                choice,

                prompt={
                    **choice.prompt,

                    "predictive_analysis": (
                        analysis
                    ),

                    "predictive_strategy": (
                        PREDICTIVE_STRATEGY
                    ),
                },
            )

        # Preserve Advanced, Optimized, Analytical
        # and Competitive behavior and validation.
        return super()._ask(
            choice,
            state,
            context,
            counter=counter,
        )


# ============================================================
# AGENT ENTRY POINT
# ============================================================

def create_agent():

    load_dotenv()

    return PredictiveAgent(
        provider_from_env()
    )
