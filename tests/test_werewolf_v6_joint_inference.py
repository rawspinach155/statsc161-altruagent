"""Mathematical and evidence tests for V6 joint inference."""

from copy import deepcopy
from math import isclose

import pytest

from examples.llm.werewolf_joint_inference import (
    analyze_joint_inference as baseline,
)

from examples.llm.werewolf_v6_joint_inference import (
    analyze_joint_inference,
)


class MockMemory:

    def __init__(self, messages=None):
        self.messages = messages or []

    def get_public_messages(self):
        return self.messages


def message(sender, content, id="a"):

    return {
        "sender": sender,
        "content": content,
        "message_id": id,
        "day_first_observed": 1,
    }


def state(
    players=8,
    role="villager",
    own=1,
):

    wolves = 3 if players == 14 else 2

    return {
        "session_id": "synthetic-test",
        "day": 1,
        "phase": "day_vote",
        "own_seat": own,
        "own_role": role,
        "all_seats": list(range(players)),
        "alive": list(range(players)),
        "dead": {},
        "investigations": {},
        "fellow_wolves": (
            [
                seat
                for seat in range(players)
                if seat != own
            ][:wolves - 1]
            if role == "wolf"
            else []
        ),
        "vote_history": [],
    }


EXPLICIT = (
    "I investigated Player0 "
    "and found them to be a wolf."
)

IMPLICIT = (
    "Player0 checked out as wolf."
)


def probability(result, seat, role="wolf"):

    return result[
        "private_probabilities"
    ][seat][role]


def test_no_evidence_matches_baseline():

    parsed = state()

    old = baseline(
        parsed,
        MockMemory(),
    )

    new = analyze_joint_inference(
        parsed,
        MockMemory(),
    )

    assert (
        old["private_probabilities"]
        == new["private_probabilities"]
    )

    assert (
        old["public_probabilities"]
        == new["public_probabilities"]
    )


def test_explicit_investigation_updates_probability():

    parsed = state()

    old = baseline(
        parsed,
        MockMemory([
            message(7, EXPLICIT),
        ]),
    )

    new = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, EXPLICIT),
        ]),
    )

    assert probability(new, 0) > probability(old, 0)

    # A public claim must not become a hard fact.
    assert 0 < probability(new, 0) < 1


def test_implicit_claim_has_less_weight():

    parsed = state()

    explicit = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, EXPLICIT),
        ]),
    )

    implicit = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, IMPLICIT),
        ]),
    )

    assert (
        probability(explicit, 0)
        > probability(implicit, 0)
        > 2 / 7
    )


def test_repeated_claims_do_not_accumulate():

    parsed = state()

    once = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, EXPLICIT),
        ]),
    )

    repeated = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, EXPLICIT, str(i))
            for i in range(5)
        ]),
    )

    assert (
        once["private_probabilities"]
        == repeated["private_probabilities"]
    )

    assert (
        once["public_probabilities"]
        == repeated["public_probabilities"]
    )


def test_competing_claims_reduce_confidence():

    parsed = state()

    report = (
        "As Seer, I investigated Player0 "
        "and can confirm they are a wolf."
    )

    single = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, report),
        ]),
    )

    competing = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, report),
            message(
                4,
                "As Seer, I investigated Player0 "
                "and can confirm they are a villager.",
                "b",
            ),
        ]),
    )

    assert (
        probability(competing, 0)
        < probability(single, 0)
    )


def test_reported_speech_does_not_update():

    parsed = state()

    empty = analyze_joint_inference(
        parsed,
        MockMemory(),
    )

    reported = analyze_joint_inference(
        parsed,
        MockMemory([
            message(
                4,
                "Player7 claims Player0 is a wolf.",
            ),
        ]),
    )

    assert reported["claims"] == {}

    assert (
        empty["private_probabilities"]
        == reported["private_probabilities"]
    )


def test_confirmed_seer_investigation_is_hard_constraint():

    parsed = state(role="seer")

    parsed["investigations"] = {
        0: "wolf",
        2: "villager",
    }

    result = analyze_joint_inference(
        parsed,
        MockMemory([
            message(
                7,
                "I investigated Player0 "
                "and found them to be a villager.",
            ),
        ]),
    )

    assert isclose(
        probability(result, 0),
        1.0,
        abs_tol=1e-8,
    )

    assert isclose(
        probability(result, 2),
        0.0,
        abs_tol=1e-8,
    )

    assert isclose(
        probability(result, 1, "seer"),
        1.0,
        abs_tol=1e-8,
    )


def test_revealed_wolf_cannot_be_true_seer():

    parsed = state()

    parsed["alive"].remove(7)

    parsed["dead"][7] = {
        "role": "wolf",
        "day": 1,
        "cause": "vote",
    }

    result = analyze_joint_inference(
        parsed,
        MockMemory([
            message(7, EXPLICIT),
        ]),
    )

    empty = analyze_joint_inference(
        parsed,
        MockMemory(),
    )

    assert isclose(
        probability(result, 7, "seer"),
        0.0,
        abs_tol=1e-8,
    )

    # A known wolf's earlier seer report should
    # not receive true-seer likelihood weight.
    assert (
        result["private_probabilities"]
        == empty["private_probabilities"]
    )


def test_private_information_not_in_public_probabilities():

    parsed = state(role="seer")

    first = deepcopy(parsed)

    first["investigations"] = {
        0: "wolf",
    }

    second = deepcopy(parsed)

    second["investigations"] = {
        0: "villager",
    }

    result_a = analyze_joint_inference(
        first,
        MockMemory(),
    )

    result_b = analyze_joint_inference(
        second,
        MockMemory(),
    )

    assert (
        result_a["public_probabilities"]
        == result_b["public_probabilities"]
    )

    assert (
        result_a["private_probabilities"]
        != result_b["private_probabilities"]
    )


@pytest.mark.parametrize("players", [7, 8, 14])
@pytest.mark.parametrize(
    "role", ["villager", "seer", "wolf"]
)
def test_probability_conservation(players, role):

    parsed = state(players, role)

    original = deepcopy(parsed)

    result = analyze_joint_inference(
        parsed,
        MockMemory(),
    )

    assert result["available"], result

    assert parsed == original

    wolves = 3 if players == 14 else 2

    expected = {
        "wolf": wolves,
        "seer": 1,
        "villager": players - wolves - 1,
    }

    for key in (
        "private_probabilities",
        "public_probabilities",
    ):

        probs = result[key]

        for values in probs.values():

            assert isclose(
                sum(values.values()),
                1.0,
                abs_tol=1e-8,
            )

            assert all(
                0 <= p <= 1
                for p in values.values()
            )

        for name, total in expected.items():

            assert isclose(
                sum(
                    values[name]
                    for values in probs.values()
                ),
                total,
                abs_tol=1e-8,
            )

    assert isclose(
        probability(
            result,
            parsed["own_seat"],
            role,
        ),
        1.0,
        abs_tol=1e-8,
    )
