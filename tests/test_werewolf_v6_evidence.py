"""Regression tests for experimental Werewolf V6."""

import pytest

from examples.llm.werewolf_v6_evidence import (
    extract_evidence,
    collect_vote_intentions,
)

from examples.llm.werewolf_evidence import (
    extract_evidence as baseline_extract,
)


SEATS = set(range(14))


POSITIVE_CASES = [
    (
        "I investigated Player0 and found that they are a wolf.",
        "investigation_claim", 0, "wolf"
    ),
    (
        "I investigated Player0 and found them to be a wolf.",
        "investigation_claim", 0, "wolf"
    ),
    (
        "Player0 checked out as villager.",
        "investigation_claim", 0, "nonwolf"
    ),
    (
        "Player0 is confirmed wolf from my investigation.",
        "investigation_claim", 0, "wolf"
    ),
    (
        "Player0 is my investigated wolf.",
        "investigation_claim", 0, "wolf"
    ),
    (
        "As Seer, I investigated Player1 and can confirm they are a wolf.",
        "investigation_claim", 1, "wolf"
    ),
    (
        "I checked Player0 and can confirm they are a villager.",
        "investigation_claim", 0, "nonwolf"
    ),
    (
        "Player1 is definitely a wolf based on my seer check.",
        "investigation_claim", 1, "wolf"
    ),
    (
        "I investigated Player5 and found them to be a werewolf.",
        "investigation_claim", 5, "wolf"
    ),
    (
        "I am the seer.",
        "explicit_seer_claim", None, None
    ),
    (
        "As Seer, I investigated Player1.",
        "explicit_seer_claim", None, None
    ),
    (
        "Let's align our votes on Player4 today.",
        "proposal", 4, None
    ),
    (
        "Let's lock in our votes on Player0 today.",
        "proposal", 0, None
    ),
    (
        "I propose voting for Player0 today.",
        "proposal", 0, None
    ),
    (
        "Let's focus our votes on Player1 today.",
        "proposal", 1, None
    ),
    (
        "Let's unite our votes on Player8 today.",
        "proposal", 8, None
    ),
    (
        "I will vote for Player3.",
        "commitment", 3, None
    ),
]


NEGATIVE_CASES = [
    "Player7 claims Player0 is a wolf.",
    "Player4 mentioned Player0 checked out as villager.",
    "Player7 made a seer claim on Player0.",
    "Player4 claims Player1 is a wolf, but I disagree.",
    "Did you investigate Player0 and find them to be a wolf?",
    "If Player0 is a wolf, we should vote for them.",
    "If I were the seer, I would investigate Player0.",
    'Player4 said "I am the seer".',
    "I did not investigate Player0.",
    "I never checked Player0.",
    "I investigated Player99 and found they are a wolf.",

    # Additional adversarial examples.
    "Player0 is confirmed wolf from my investigation?",
    "Player2 mentioned Player0 is my investigated wolf.",
    "Player0 checked out as villager, but I am not sure.",
    "I investigated Player0 and found them to be a wolf or villager.",
    "Let's focus our votes on Player1 or Player2.",
    "If necessary, let's unite our votes on Player8.",
    'Player2 said "Hello. I am the seer."',
    "I investigated Player99 and found them to be a wolf.",
    "Player0 is possibly a wolf based on my seer check.",
    "Did Player0 check out as villager?",
]


def matches(signals, kind, target, role):

    return any(
        signal["kind"] == kind
        and signal["target"] == target
        and (
            role is None
            or signal.get("claimed_role") == role
        )
        for signal in signals
    )


@pytest.mark.parametrize(
    "message,kind,target,role",
    POSITIVE_CASES,
)
def test_positive_recognition(
    message,
    kind,
    target,
    role,
):

    signals = extract_evidence(message, SEATS)

    assert matches(
        signals, kind, target, role
    ), signals


@pytest.mark.parametrize(
    "message",
    NEGATIVE_CASES,
)
def test_false_positive_rejection(message):

    signals = extract_evidence(message, SEATS)

    forbidden = {
        "investigation_claim",
        "explicit_seer_claim",
        "commitment",
        "proposal",
    }

    assert not any(
        signal["kind"] in forbidden
        for signal in signals
    ), signals


def test_duplicate_claim_not_counted_twice():

    message = (
        "I investigated Player0 and found them to be a wolf. "
        "I investigated Player0 and found them to be a wolf."
    )

    claims = [
        item
        for item in extract_evidence(message, SEATS)
        if item["kind"] == "investigation_claim"
    ]

    assert len(claims) == 1


def test_baseline_extractor_unchanged():

    assert baseline_extract(
        "I investigated Player0 and found them to be a wolf.",
        SEATS,
    ) == []


def test_explicit_seer_and_investigation():

    signals = extract_evidence(
        "As Seer, I investigated Player1 "
        "and can confirm they are a wolf.",
        SEATS,
    )

    assert matches(
        signals,
        "explicit_seer_claim",
        None,
        None,
    )

    assert matches(
        signals,
        "investigation_claim",
        1,
        "wolf",
    )


class MockMemory:

    def __init__(self, messages):
        self.messages = messages

    def get_public_messages(self):
        return self.messages


def make_message(sender, content, message_id):

    return {
        "sender": sender,
        "content": content,
        "message_id": message_id,
        "day_first_observed": 1,
    }


def make_parsed():

    return {
        "alive": list(range(8)),
        "all_seats": list(range(8)),
        "own_seat": 7,
        "day": 1,
    }


def test_repeated_proposals_not_independent():

    memory = MockMemory([
        make_message(
            1,
            "Let's focus our votes on Player3.",
            "a",
        ),
        make_message(
            1,
            "Let's unite our votes on Player3.",
            "b",
        ),
    ])

    result = collect_vote_intentions(
        make_parsed(),
        memory,
    )

    assert len(result["intentions"]) == 1
    assert result["intentions"][1]["target"] == 3


def test_commitment_not_overwritten_by_suspicion():

    memory = MockMemory([
        make_message(
            1,
            "I will vote for Player3.",
            "a",
        ),
        make_message(
            1,
            "I suspect Player4.",
            "b",
        ),
    ])

    result = collect_vote_intentions(
        make_parsed(),
        memory,
    )

    assert result["intentions"][1]["target"] == 3

    assert (
        result["intentions"][1]["kind"]
        == "commitment"
    )


def test_vote_retraction():

    memory = MockMemory([
        make_message(
            1,
            "I will vote for Player3.",
            "a",
        ),
        make_message(
            1,
            "I won't vote for Player3.",
            "b",
        ),
    ])

    result = collect_vote_intentions(
        make_parsed(),
        memory,
    )

    assert 1 not in result["intentions"]


def test_multiple_proposals_remain_ambiguous():

    memory = MockMemory([
        make_message(
            1,
            "Let's focus our votes on Player3. "
            "Let's unite our votes on Player4.",
            "a",
        ),
    ])

    result = collect_vote_intentions(
        make_parsed(),
        memory,
    )

    assert 1 not in result["intentions"]
