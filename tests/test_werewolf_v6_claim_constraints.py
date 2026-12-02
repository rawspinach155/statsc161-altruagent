"""Tests for mechanically inconsistent public claims."""

from math import isclose

from examples.llm.werewolf_v6_claim_constraints import (
    assess_claim_constraints,
)

from examples.llm.werewolf_v6_joint_inference import (
    analyze_joint_inference,
)


class MockMemory:

    def __init__(self, messages):
        self.messages = messages

    def get_public_messages(self):
        return self.messages


def state(day=1, players=8):

    return {
        "session_id": "constraint-test",
        "day": day,
        "phase": "day_vote",
        "own_seat": 1,
        "own_role": "villager",
        "all_seats": list(range(players)),
        "alive": list(range(players)),
        "dead": {},
        "investigations": {},
        "fellow_wolves": [],
        "vote_history": [],
    }


def report(target, role, day, id):

    return {
        "sender": 7,
        "content": (
            f"I investigated Player{target} "
            f"and found them to be a {role}."
        ),
        "message_id": id,
        "day_first_observed": day,
    }


def get_assessment(parsed, messages):

    return assess_claim_constraints(
        parsed,
        MockMemory(messages),
    )[7]


def test_one_investigation_on_day_one():

    assessment = get_assessment(
        state(),
        [
            report(0, "wolf", 1, "a"),
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]


def test_three_investigations_on_day_one():

    assessment = get_assessment(
        state(),
        [
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 1, "b"),
            report(3, "villager", 1, "c"),
        ],
    )

    assert not assessment[
        "mechanically_consistent"
    ]

    assert any(
        item["kind"]
        == "investigation_capacity_exceeded"

        for item in assessment["violations"]
    )


def test_historical_violation_persists():

    assessment = get_assessment(
        state(day=3),
        [
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 1, "b"),
            report(3, "villager", 1, "c"),
        ],
    )

    assert not assessment[
        "mechanically_consistent"
    ]

    assert assessment["violations"][0]["day"] == 1


def test_delayed_disclosure_is_permitted():

    assessment = get_assessment(
        state(day=3),
        [
            report(0, "wolf", 3, "a"),
            report(2, "wolf", 3, "b"),
            report(3, "villager", 3, "c"),
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]


def test_repeated_report_does_not_use_capacity():

    assessment = get_assessment(
        state(),
        [
            report(0, "wolf", 1, str(i))
            for i in range(5)
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]

    assert (
        assessment["distinct_investigation_targets"]
        == 1
    )


def test_one_new_investigation_each_day():

    assessment = get_assessment(
        state(day=3),
        [
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 2, "b"),
            report(3, "villager", 3, "c"),
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]


def test_too_many_claimed_wolves():

    assessment = get_assessment(
        state(day=3),
        [
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 2, "b"),
            report(3, "wolf", 3, "c"),
        ],
    )

    assert any(
        item["kind"] == "too_many_claimed_wolves"

        for item in assessment["violations"]
    )


def test_three_wolves_possible_in_fourteen_players():

    assessment = get_assessment(
        state(day=3, players=14),
        [
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 2, "b"),
            report(3, "wolf", 3, "c"),
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]


def test_conflicting_results():

    assessment = get_assessment(
        state(day=2),
        [
            report(0, "wolf", 1, "a"),
            report(0, "villager", 2, "b"),
        ],
    )

    assert any(
        item["kind"] == "conflicting_results"

        for item in assessment["violations"]
    )


def test_missing_report_day_does_not_invent_violation():

    assessment = get_assessment(
        state(),
        [
            report(0, "wolf", None, "a"),
            report(2, "wolf", None, "b"),
        ],
    )

    assert assessment[
        "mechanically_consistent"
    ]


def test_invalid_history_does_not_receive_rewards():

    parsed = state()

    legitimate = analyze_joint_inference(
        parsed,
        MockMemory([
            report(0, "wolf", 1, "a"),
        ]),
    )

    invalid = analyze_joint_inference(
        parsed,
        MockMemory([
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 1, "b"),
            report(3, "villager", 1, "c"),
        ]),
    )

    good = legitimate["private_probabilities"]
    bad = invalid["private_probabilities"]

    assert bad[7]["seer"] < good[7]["seer"]

    assert bad[0]["wolf"] < good[0]["wolf"]

    assert bad[2]["wolf"] < 0.5

    # Public statements remain soft evidence.
    assert 0 < bad[7]["seer"] < 1

    assert 0 < bad[7]["wolf"] < 1


def test_invalid_claim_probability_conservation():

    result = analyze_joint_inference(
        state(),
        MockMemory([
            report(0, "wolf", 1, "a"),
            report(2, "wolf", 1, "b"),
            report(3, "villager", 1, "c"),
        ]),
    )

    assert result["available"]

    for key in (
        "private_probabilities",
        "public_probabilities",
    ):

        probabilities = result[key]

        for role, expected in (
            ("wolf", 2),
            ("seer", 1),
            ("villager", 5),
        ):

            actual = sum(
                values[role]

                for values
                in probabilities.values()
            )

            assert isclose(
                actual,
                expected,
                abs_tol=1e-8,
            )
