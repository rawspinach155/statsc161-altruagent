"""Offline tests for village voting quality assessment."""

from copy import deepcopy

from examples.llm.werewolf_decision_quality import (
    assess_vote,
)


def make_parsed(role="villager"):

    return {
        "session_id": "quality-test",
        "day": 1,
        "phase": "day_vote",
        "own_seat": 3,
        "own_role": role,
        "all_seats": list(range(16)),
        "alive": list(range(16)),
        "dead": {},
        "investigations": {},
        "fellow_wolves": (
            [0, 1, 2] if role == "wolf" else []
        ),
        "vote_history": [],
    }


def make_joint():

    rows = [
        [seat, 0.26, 0.06, 0.25, 0.0625]
        for seat in range(16)
    ]

    rows[0] = [0, 0.3614, 0.062, 0.35, 0.06]

    rows[2] = [2, 0.2482, 0.1315, 0.24, 0.13]

    rows[3] = [3, 0.0, 0.0, 0.25, 0.0625]

    return {
        "role_probabilities": rows,
        "public_claims": {
            2: {
                "explicit_seer_claim": False,
                "investigations": {
                    0: ["wolf"],
                },
            },
        },
    }


legal = set(range(16)) - {3}


def check(name, parsed, joint, target, expected, kind=None):

    result = assess_vote(
        parsed,
        joint,
        target,
        legal,
    )

    assert result["reconsider"] == expected, (
        name,
        result,
    )

    if kind:

        assert kind in {
            item["kind"]
            for item in result["concerns"]
        }, result

    print("PASS:", name)


def main():

    # Reproduce the problematic first competitive
    # game using estimated, not hidden, roles.

    check(
        "Vote against plausible investigation claimant",
        make_parsed(),
        make_joint(),
        2,
        True,
        "investigation_claimant_targeted",
    )

    check(
        "Vote against reported wolf",
        make_parsed(),
        make_joint(),
        0,
        False,
    )

    check(
        "Weak ordinary suspicion differences",
        make_parsed(),
        make_joint(),
        5,
        False,
    )

    check(
        "Wolf decision unchanged",
        make_parsed("wolf"),
        make_joint(),
        2,
        False,
    )

    # Seer with verified private information.

    parsed = make_parsed("seer")
    parsed["investigations"] = {
        0: "wolf",
        5: "villager",
    }

    check(
        "Seer ignores verified wolf",
        parsed,
        make_joint(),
        5,
        True,
        "verified_wolf_available",
    )

    check(
        "Seer votes for verified wolf",
        parsed,
        make_joint(),
        0,
        False,
    )

    check(
        "Seer abstains despite verified wolf",
        parsed,
        make_joint(),
        16,
        True,
        "verified_wolf_available",
    )

    # Large probability difference.

    joint = make_joint()
    joint["role_probabilities"][0][1] = 0.80

    check(
        "Substantial suspicion difference",
        make_parsed(),
        joint,
        5,
        True,
        "large_suspicion_difference",
    )

    # Small probability difference.

    joint = make_joint()
    joint["role_probabilities"][0][1] = 0.40

    check(
        "Small suspicion difference",
        make_parsed(),
        joint,
        5,
        False,
    )

    # Night actions are excluded.

    parsed = make_parsed("seer")
    parsed["phase"] = "night_seer"

    check(
        "Night investigation unchanged",
        parsed,
        make_joint(),
        2,
        False,
    )

    # Eliminated claimed wolf cannot be voted for.

    parsed = make_parsed()
    parsed["alive"].remove(0)

    parsed["dead"][0] = {
        "role": "wolf",
        "day": 1,
        "cause": "vote",
    }

    check(
        "Dead investigation target",
        parsed,
        make_joint(),
        2,
        False,
    )

    # Review must not mutate the input context.

    parsed = make_parsed()
    joint = make_joint()

    before = deepcopy((parsed, joint))

    assess_vote(parsed, joint, 2, legal)

    assert (parsed, joint) == before

    print("PASS: Input integrity")

    print("\nTotal tests passed: 12")
    print("API requests: 0")


if __name__ == "__main__":
    main()
