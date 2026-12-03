"""Convert tactical search rankings into legal joint-action candidates.

The LLM chooses between candidates or proposes an
alternative legal action.

No automatic tactical selection is performed.
"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite

from examples.llm.base import (
    InvalidChoice,
)

from examples.llm.pokemon_stats import normalize


MAX_CANDIDATES = 5


def slot_options(choice, slot_number):

    for slot in choice.prompt.get("slots", []):

        if slot.get("slot") == slot_number:

            return slot.get("options") or []

    return []


def find_option(choice, slot_number, index):

    for option in slot_options(
        choice, slot_number
    ):

        if option.get("option") == index:

            return option

    return None


def legal_targets(option):

    targets = []

    for target in option.get("targets") or []:

        if isinstance(target, dict):

            targets.append(
                target.get("target")
            )

        else:

            targets.append(target)

    return targets


def describe_option(option, target):

    kind = option.get("type")

    if kind == "pass":

        return "Pass"

    if kind == "switch":

        return (
            "Switch to "
            + str(option.get("species"))
        )

    move = option.get("move_id")

    for entry in option.get("targets") or []:

        if not isinstance(entry, dict):
            continue

        if entry.get("target") == target:

            return (
                f"{move} -> "
                f"{entry.get('is', target)}"
            )

    if target is not None:

        return f"{move} -> target {target}"

    return str(move)


def ranking_to_answer(choice, ranking):

    answer = {}

    actions = ranking.get("actions") or []

    for action in actions:

        actor = action.get("actor")

        if actor not in {"ally0", "ally1"}:

            return None

        slot_number = int(actor[-1])

        slot_key = f"slot_{slot_number}"

        if slot_key in answer:

            return None

        index = action.get("option")

        if (
            not isinstance(index, int)
            or isinstance(index, bool)
        ):

            return None

        option = find_option(
            choice, slot_number, index
        )

        if option is None:

            return None

        if option.get("type") != "move":

            return None

        # Ensure the simulator's move corresponds
        # to the original legal option index.

        if normalize(
            option.get("move_id")
        ) != normalize(
            action.get("move")
        ):

            return None

        target = action.get("target")

        targets = legal_targets(option)

        if targets:

            if (
                isinstance(target, bool)
                or target not in targets
            ):

                return None

        else:

            target = None

        answer[slot_key] = {

            "option": index,

            "target": target,
        }

    # A missing actor can be filled only when
    # its slot explicitly requires a pass.

    for slot_number in (0, 1):

        slot_key = f"slot_{slot_number}"

        if slot_key in answer:

            continue

        options = slot_options(
            choice, slot_number
        )

        if not options:

            return None

        if not all(

            option.get("type") == "pass"

            for option in options
        ):

            return None

        answer[slot_key] = {

            "option": options[0]["option"],

            "target": None,
        }

    return answer


def action_signature(answer):

    return tuple(

        (

            answer[f"slot_{slot}"]["option"],

            answer[f"slot_{slot}"]["target"],
        )

        for slot in (0, 1)
    )


def build_tactical_candidates(
    choice,
    max_candidates=MAX_CANDIDATES,
):

    predictive = choice.prompt.get(
        "predictive_analysis"
    ) or {}

    search = predictive.get(
        "tactical_search"
    ) or {}

    if not search.get("available"):

        return []

    candidates = []

    signatures = set()

    for ranking in search.get("rankings") or []:

        answer = ranking_to_answer(
            choice, ranking
        )

        if answer is None:

            continue

        signature = action_signature(answer)

        if signature in signatures:

            continue

        try:

            # Validate against the existing builder.
            # Never bypass the original adapter.

            payload = choice.build(
                deepcopy(answer)
            )

        except (InvalidChoice, KeyError,
                TypeError, ValueError):

            continue

        # Also confirm that inherited repair logic
        # did not silently change the mapped action.

        consistent = True

        for slot_number in (0, 1):

            slot_key = f"slot_{slot_number}"

            selected = answer[slot_key]

            option = find_option(
                choice,
                slot_number,
                selected["option"],
            )

            actual = payload.get(slot_key) or {}

            if actual.get("type") != option.get("type"):

                consistent = False

                break

            if option.get("type") == "move":

                if normalize(
                    actual.get("move_id")
                ) != normalize(
                    option.get("move_id")
                ):

                    consistent = False

                    break

                if (
                    legal_targets(option)

                    and actual.get("target")
                    != selected["target"]
                ):

                    consistent = False

                    break

        if not consistent:

            continue

        score = ranking.get(

            "robust_score",

            ranking.get("risk_adjusted_score"),
        )

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not isfinite(score)
        ):

            continue

        descriptions = []

        for slot_number in (0, 1):

            selected = answer[
                f"slot_{slot_number}"
            ]

            option = find_option(

                choice,

                slot_number,

                selected["option"],
            )

            descriptions.append({

                "slot": slot_number,

                "action": describe_option(

                    option,

                    selected["target"],
                ),
            })

        candidate = {

            "candidate_id": (
                f"C{len(candidates) + 1}"
            ),

            "actions": descriptions,

            "score": score,

            "category": ranking.get(
                "category"
            ),

            "expected_ally_knockouts": ranking.get(
                "expected_ally_knockouts"
            ),

            "expected_opponent_knockouts": ranking.get(
                "expected_opponent_knockouts"
            ),

            "worst_score": ranking.get(

                "worst_scenario_score",

                ranking.get("worst_response_score"),
            ),

            "answer": answer,

            "validated_payload": payload,
        }

        candidates.append(candidate)

        signatures.add(signature)

        if len(candidates) >= max_candidates:

            break

    return candidates
