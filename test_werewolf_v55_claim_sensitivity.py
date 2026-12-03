"""Offline sensitivity analysis for explicit seer claim weights."""

from unittest.mock import patch

import examples.llm.werewolf_joint_inference as joint

from examples.llm.werewolf_evidence_v55 import (
    extract_evidence,
)


class SyntheticMemory:

    def __init__(self, messages):
        self.messages = messages

    def get_public_messages(self):
        return self.messages


parsed = {
    "session_id": "claim-sensitivity",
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


messages = [
    {
        "sender": 2,
        "content": (
            "Player0 is confirmed wolf "
            "from my investigation."
        ),
        "message_id": 1,
        "day_first_observed": 1,
    },
    {
        "sender": 0,
        "content": (
            "I am the seer. "
            "Player2 is confirmed wolf "
            "from my investigation."
        ),
        "message_id": 2,
        "day_first_observed": 1,
    },
]

original_weight = joint.claim_log_weight


def make_weight_function(explicit_bonus):

    def adjusted_weight(world, claims):

        score = original_weight(world, claims)

        profile = claims.get(world["seer"], {})

        if profile.get("explicit_claim"):

            # Replace original 1.5 bonus.
            score += explicit_bonus - 1.5

        return score

    return adjusted_weight


print("=== EXPLICIT SEER CLAIM SENSITIVITY ===")

print(
    f"{'Bonus':>8}"
    f"{'P0 Wolf':>12}"
    f"{'P0 Seer':>12}"
    f"{'P2 Wolf':>12}"
    f"{'P2 Seer':>12}"
    f"{'Seer Ratio':>13}"
)

for bonus in (1.5, 1.0, 0.75, 0.5, 0.25, 0.0):

    with patch.object(
        joint,
        "extract_evidence",
        extract_evidence,
    ), patch.object(
        joint,
        "claim_log_weight",
        make_weight_function(bonus),
    ):

        result = joint.analyze_joint_inference(
            parsed,
            SyntheticMemory(messages),
        )

    assert result["available"]

    p0 = result["private_probabilities"][0]
    p2 = result["private_probabilities"][2]

    ratio = p0["seer"] / p2["seer"]

    print(
        f"{bonus:>8.2f}"
        f"{p0['wolf']:>12.4f}"
        f"{p0['seer']:>12.4f}"
        f"{p2['wolf']:>12.4f}"
        f"{p2['seer']:>12.4f}"
        f"{ratio:>13.4f}"
    )

print("\nOriginal implementation unchanged.")
print("API requests: 0")
