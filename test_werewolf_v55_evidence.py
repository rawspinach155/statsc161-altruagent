"""Regression tests for expanded investigation recognition."""

from examples.llm.werewolf_evidence import (
    extract_evidence as original,
)

from examples.llm.werewolf_evidence_v55 import (
    extract_evidence as expanded,
)


POSITIVE_CASES = [

    (
        "Player0 checked out as wolf on Night 1.",
        0, "wolf"
    ),

    (
        "Player0 is confirmed wolf from my investigation.",
        0, "wolf"
    ),

    (
        "Player0 is my confirmed investigation target "
        "from Night 1 as a wolf.",
        0, "wolf"
    ),

    (
        "Player5, I have investigated Player0 "
        "and found them to be a wolf.",
        0, "wolf"
    ),

    (
        "I investigated Player0 and they are a wolf.",
        0, "wolf"
    ),

    (
        "My investigation revealed Player0 is a wolf.",
        0, "wolf"
    ),

    (
        "I investigated Player4 and found them "
        "to be innocent.",
        4, "nonwolf"
    ),

    (
        "Player6 is confirmed villager from my investigation.",
        6, "nonwolf"
    ),

    (
        "My Night 2 investigation revealed Player8 is a wolf.",
        8, "wolf"
    ),

    (
        "I checked Player3 last night and found them "
        "to be a wolf.",
        3, "wolf"
    ),
]


NEGATIVE_CASES = [

    "I suspect Player0 is a wolf.",

    "Player2 claims Player0 is confirmed wolf "
    "from my investigation.",

    "If Player0 is confirmed wolf from my investigation, "
    "we should vote for them.",

    "Did Player0 check out as wolf on Night 1?",

    "Player0 is my confirmed investigation from Night 1.",

    "I never investigated Player0.",

    "I didn't investigate Player0 and find them to be a wolf.",

    "Player0 looks suspicious.",

    "Player99 is confirmed wolf from my investigation.",

    '"Player0 is confirmed wolf from my investigation."',

    "I am pretending Player0 is confirmed wolf "
    "from my investigation.",

    "Player0 is not confirmed wolf from my investigation.",
]


def get_claims(extractor, message):

    return [
        item
        for item in extractor(
            message,
            valid_seats=range(16),
        )
        if item["kind"] == "investigation_claim"
    ]


def main():

    old_hits = 0
    new_hits = 0

    for text, target, role in POSITIVE_CASES:

        expected = {
            "kind": "investigation_claim",
            "target": target,
            "claimed_role": role,
        }

        old = get_claims(original, text)
        new = get_claims(expanded, text)

        old_hits += expected in old
        new_hits += expected in new

        assert expected in new, (text, new)

        assert new.count(expected) == 1

        assert len(new) == 1, (text, new)

        print("PASS POSITIVE:", text)

    for text in NEGATIVE_CASES:

        new = get_claims(expanded, text)

        assert not new, (text, new)

        print("PASS NEGATIVE:", text)

    # Existing explicit seer recognition is preserved.
    assert {
        "kind": "explicit_seer_claim",
        "target": None,
    } in expanded("I am the seer.", range(16))

    # Repeated identical reports are not duplicated.
    text = (
        "Player0 is confirmed wolf from my investigation. "
        "Player0 is confirmed wolf from my investigation."
    )

    assert len(get_claims(expanded, text)) == 1

    print("\n=== EXTRACTION SUMMARY ===")
    print("Original positive hits:", old_hits)
    print("Expanded positive hits:", new_hits)
    print("Positive cases:", len(POSITIVE_CASES))
    print("Negative cases:", len(NEGATIVE_CASES))
    print("Explicit seer recognition: PASS")
    print("Duplicate suppression: PASS")
    print("API requests: 0")


if __name__ == "__main__":
    main()
