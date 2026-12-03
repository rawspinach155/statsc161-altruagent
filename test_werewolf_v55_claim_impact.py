"""Compare original and expanded claim recognition offline."""

from unittest.mock import patch
from math import isclose

import examples.llm.werewolf_joint_inference as joint

from examples.llm.werewolf_evidence import (
    extract_evidence as original,
)

from examples.llm.werewolf_evidence_v55 import (
    extract_evidence as expanded,
)


class SyntheticMemory:

    def __init__(self, messages):
        self.messages = messages

    def get_public_messages(self):
        return self.messages


parsed = {
    "session_id": "offline-claim-comparison",
    "day": 1,
    "phase": "day_vote",
    "own_seat": 3,
    "own_role": "villager",
    "all_seats": list(range(16)),
    "alive": list(range(16)),
    "dead": {},
    "investigations": {},
    "fellow_wolves": [],
    "vote_history": [],
}


reports = [
    "Player0 checked out as wolf on Night 1.",

    "Player0 is confirmed wolf from my investigation.",

    "Player0 is my confirmed investigation target "
    "from Night 1 as a wolf.",

    "I have investigated Player0 and found them "
    "to be a wolf.",
]


def make_memory(contents):

    return SyntheticMemory([
        {
            "sender": 2,
            "content": text,
            "message_id": index,
            "day_first_observed": 1,
        }
        for index, text in enumerate(contents)
    ])


def analyze(extractor, contents):

    memory = make_memory(contents)

    # Temporary offline substitution only.
    with patch.object(
        joint,
        "extract_evidence",
        extractor,
    ):

        result = joint.analyze_joint_inference(
            parsed,
            memory,
        )

    assert result["available"], result

    return result


baseline = analyze(original, reports)

improved = analyze(expanded, reports)

single_report = analyze(
    expanded,
    [reports[1]],
)


print("=== CLAIM EXTRACTION ===")

print("Original claims:", baseline["claims"])
print("Expanded claims:", improved["claims"])


print("\n=== PRIVATE ROLE PROBABILITIES ===")

print(
    f"{'Seat':<8}"
    f"{'Old Wolf':>12}"
    f"{'New Wolf':>12}"
    f"{'Old Seer':>12}"
    f"{'New Seer':>12}"
)

for seat in range(16):

    old = baseline["private_probabilities"][seat]

    new = improved["private_probabilities"][seat]

    print(
        f"{seat:<8}"
        f"{old['wolf']:>12.4f}"
        f"{new['wolf']:>12.4f}"
        f"{old['seer']:>12.4f}"
        f"{new['seer']:>12.4f}"
    )


print("\n=== CORRECTNESS CHECKS ===")

assert (
    improved["private_probabilities"][0]["wolf"]
    >
    baseline["private_probabilities"][0]["wolf"]
)

print("Reported wolf probability increases: PASS")


assert (
    improved["private_probabilities"][2]["seer"]
    >
    baseline["private_probabilities"][2]["seer"]
)

print("Claimant seer probability increases: PASS")


for seat in range(16):

    for role in ("wolf", "seer", "villager"):

        assert isclose(
            improved["private_probabilities"][seat][role],
            single_report["private_probabilities"][seat][role],
            abs_tol=1e-8,
        )

print("Repeated reports do not multiply evidence: PASS")


assert improved["private_probabilities"][0]["wolf"] < 1

assert improved["private_probabilities"][2]["seer"] < 1

print("Unverified claims remain probabilistic: PASS")


for key in (
    "private_probabilities",
    "public_probabilities",
):

    probabilities = improved[key]

    expected = {
        "wolf": 4,
        "seer": 1,
        "villager": 11,
    }

    for role, count in expected.items():

        assert isclose(
            sum(
                row[role]
                for row in probabilities.values()
            ),
            count,
            abs_tol=1e-6,
        )

print("Role probability conservation: PASS")

print("API requests: 0")
