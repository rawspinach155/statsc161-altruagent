"""Simplified LLM tactical candidate selection.

Preserves original legal action validation.
The model remains responsible for strategic selection.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from examples.llm.base import (
    InvalidChoice,
    object_schema,
)

from examples.llm.pokemon_candidate_choice import (
    build_tactical_candidates,
    action_signature,
)


MIN_CANDIDATES = 2


CONFLICTING_PROMPT_KEYS = {

    "advanced_tactical_analysis",
    "advanced_strategy",
    "numerical_analysis",
    "analysis_instructions",
    "predictive_analysis",
    "predictive_strategy",
    "memory_strategy",
}


CANDIDATE_STRATEGY = [

    "Choose the joint action that best advances "
    "your chance of winning the battle.",

    "The tactical candidates have already been "
    "evaluated through numerical simulation.",

    "Prefer a strong evaluated candidate when "
    "its assumptions fit the current situation.",

    "Consider expected knockouts, allied survival, "
    "worst-case outcomes and future positioning.",

    "Avoid wasting both attacks on an opponent "
    "likely to successfully Protect.",

    "Protect from a previous turn is no longer active. "
    "Consecutive attempts have reduced estimated success.",

    "Ordinary spread moves do not bypass Protect.",

    "Do not choose double Protect merely because "
    "it avoids immediate damage. Consider what "
    "you gain from spending the turn defensively.",

    "Choose alternative only when a concrete "
    "strategic consideration justifies a different "
    "legal action.",

    "Switching, unsupported mechanics and longer-term "
    "positioning may justify an alternative.",

    "Simulation scores are approximate one-turn "
    "utilities, not match win probabilities.",

]


def adapt_candidate_choice(
    choice,
    state,
    log=print,
):

    if choice.kind != "doubles_turn":

        return choice

    observation = state.raw.get(
        "observation"
    ) or {}

    if any(
        observation.get("force_switch") or []
    ):

        return choice

    candidates = build_tactical_candidates(
        choice
    )

    if len(candidates) < MIN_CANDIDATES:

        return choice

    by_id = {

        candidate["candidate_id"]: candidate

        for candidate in candidates
    }

    by_signature = {

        action_signature(candidate["answer"]):
            candidate

        for candidate in candidates
    }

    predictive = choice.prompt.get(
        "predictive_analysis"
    ) or {}

    search = predictive.get(
        "tactical_search"
    ) or {}

    # Preserve original legal options and useful
    # battle context, but remove competing rankings.

    prompt = {

        key: value

        for key, value in choice.prompt.items()

        if key not in CONFLICTING_PROMPT_KEYS
    }

    prompt["tactical_candidates"] = [

        {

            key: value

            for key, value in candidate.items()

            if key not in {
                "answer",
                "validated_payload",
            }
        }

        for candidate in candidates
    ]

    prompt["simulation_context"] = {

        "ranking_stage": search.get(
            "ranking_stage"
        ),

        "coverage": search.get("coverage"),

        "estimated_species": search.get(
            "estimated_species", []
        ),

        "move_hypotheses": search.get(
            "move_hypotheses", {}
        ),

        "behavior_weighting": search.get(
            "behavior_weighting", {}
        ),

        "behavior_weighting_by_scenario": search.get(
            "behavior_weighting_by_scenario", []
        ),

        "assumptions": search.get(
            "assumptions", []
        ),
    }

    prompt["protection_guidance"] = (
        predictive.get(
            "protection_guidance", {}
        )
    )

    prompt["candidate_strategy"] = (
        CANDIDATE_STRATEGY
    )

    prompt["instructions"] = (

        "Select one candidate_id from the listed "
        "tactical candidates, or 'alternative'. "

        "For a listed candidate, slot_0 and slot_1 "
        "are ignored; provide null for both. "

        "For alternative, supply both original slot "
        "option indices and their legal targets. "

        "Explain the concrete strategic reason "
        "in reasoning_summary. "

        "Never invent moves, targets, or switches."
    )

    original_properties = choice.schema[
        "properties"
    ]

    slot_schema = {

        "anyOf": [

            original_properties["slot_0"],

            {"type": "null"},
        ]
    }

    second_slot_schema = {

        "anyOf": [

            original_properties["slot_1"],

            {"type": "null"},
        ]
    }

    schema = object_schema({

        "candidate_id": {

            "type": "string",

            "enum": [
                *by_id,
                "alternative",
            ],
        },

        "slot_0": slot_schema,

        "slot_1": second_slot_schema,

    })

    def build(answer):

        selected = answer.get(
            "candidate_id"
        )

        reasoning = str(
            answer.get("reasoning_summary") or ""
        ).strip()

        if selected in by_id:

            candidate = by_id[selected]

            original_answer = deepcopy(
                candidate["answer"]
            )

            original_answer[
                "reasoning_summary"
            ] = reasoning

            payload = choice.build(
                original_answer
            )

            if payload != candidate[
                "validated_payload"
            ]:

                raise InvalidChoice(
                    "Selected candidate changed during "
                    "legal action validation."
                )

            log(
                "[v9] Selected "
                f"{selected} "
                f"Score={candidate['score']} "
                f"Payload={payload}"
            )

            return payload

        if selected != "alternative":

            raise InvalidChoice(
                "Unknown candidate_id."
            )

        if not reasoning:

            raise InvalidChoice(
                "Alternative actions require "
                "a concrete strategic reason."
            )

        original_answer = {

            "slot_0": answer.get("slot_0"),

            "slot_1": answer.get("slot_1"),

            "reasoning_summary": reasoning,
        }

        # Original builder remains authoritative.

        payload = choice.build(
            deepcopy(original_answer)
        )

        matched = None

        try:

            signature = action_signature(
                original_answer
            )

            matched = by_signature.get(
                signature
            )

        except (KeyError, TypeError):

            pass

        log(

            "[v9] Alternative selected "
            f"MatchedCandidate="
            f"{matched['candidate_id'] if matched else None} "
            f"Payload={payload}"
        )

        return payload

    log(
        "[v9] Candidate interface enabled "
        f"Candidates={len(candidates)} "
        f"Stage={search.get('ranking_stage')}"
    )

    return replace(

        choice,

        prompt=prompt,

        schema=schema,

        build=build,
    )
