"""Expanded conservative investigation-claim extraction.

Public claims are unverified statements, not confirmed roles.
No hidden information or historical game files are used.
"""

from __future__ import annotations

import re

from examples.llm.werewolf_evidence import (
    extract_evidence as extract_original_evidence,
    normalize_text,
    normalize_claimed_role,
    safe_clause,
)


PLAYER = r"player\s*(?P<target>\d+)\b"

ROLE = (
    r"(?P<role>"
    r"non[- ]?wolves|non[- ]?wolf|"
    r"not a wolf|werewolves|werewolf|"
    r"villagers|villager|wolves|wolf|innocent"
    r")\b"
)

EXPANDED_INVESTIGATION_PATTERNS = [

    # I investigated Player0 and found them to be a wolf.
    re.compile(
        rf"\bi\s+(?:have\s+)?"
        rf"(?:investigated|checked|inspected)\s+"
        rf"{PLAYER}\s+"
        rf"(?:and\s+)?"
        rf"found\s+(?:them|him|her)\s+"
        rf"to be\s+(?:a\s+)?{ROLE}"
    ),

    # Player0 is confirmed wolf from my investigation.
    re.compile(
        rf"\b{PLAYER}\s+"
        rf"(?:is|was)\s+"
        rf"(?:confirmed\s+)?"
        rf"(?:a\s+)?{ROLE}\s+"
        rf"(?:from|by|based on)\s+"
        rf"my\s+(?:investigation|check|inspection)\b"
    ),

    # Player0 is my confirmed investigation target
    # from Night 1 as a wolf.
    re.compile(
        rf"\b{PLAYER}\s+"
        rf"(?:is|was)\s+my\s+"
        rf"(?:confirmed\s+)?"
        rf"(?:investigation|check)\s+"
        rf"(?:target\s+)?"
        rf"(?:from\s+night\s+\d+\s+)?"
        rf"as\s+(?:a\s+)?{ROLE}"
    ),

    # Player0 checked out as wolf on Night 1.
    re.compile(
        rf"^{PLAYER}\s+"
        rf"checked out as\s+"
        rf"(?:a\s+)?{ROLE}\s+"
        rf"(?:on|during)\s+night\s+\d+\b"
    ),

    # My Night 1 investigation revealed Player0 is a wolf.
    re.compile(
        rf"\bmy\s+night\s+\d+\s+"
        rf"(?:investigation|check)\s+"
        rf"(?:shows|showed|reveals|revealed)\s+"
        rf"(?:that\s+)?{PLAYER}\s+"
        rf"(?:is|was)\s+(?:a\s+)?{ROLE}"
    ),

    # I checked Player0 last night. This pattern
    # requires an explicit result in the same clause.
    re.compile(
        rf"\bi\s+(?:have\s+)?"
        rf"(?:investigated|checked|inspected)\s+"
        rf"{PLAYER}\s+"
        rf"(?:last night|on night\s+\d+)\s*"
        rf"[:,]?\s*"
        rf"(?:and\s+)?"
        rf"(?:they are|they were|"
        rf"found them to be|result was)\s+"
        rf"(?:a\s+)?{ROLE}"
    ),
]


NEGATED_REPORT = re.compile(
    r"\b(?:did not|didn't|never|cannot|can't|"
    r"not confirmed|not sure|pretend|pretending)\b"
)


def extract_evidence(content, valid_seats=None):

    allowed = (
        set(valid_seats)
        if valid_seats is not None
        else None
    )

    evidence = extract_original_evidence(
        content,
        allowed,
    )

    text = normalize_text(content)

    clauses = re.findall(
        r"[^.!?;]+[.!?;]?",
        text,
    )

    for clause in clauses:

        clause = clause.strip()

        if not safe_clause(clause):
            continue

        if NEGATED_REPORT.search(clause):
            continue

        for pattern in EXPANDED_INVESTIGATION_PATTERNS:

            for match in pattern.finditer(clause):

                target = int(match.group("target"))

                if allowed is not None and target not in allowed:
                    continue

                signal = {
                    "kind": "investigation_claim",
                    "target": target,
                    "claimed_role": normalize_claimed_role(
                        match.group("role")
                    ),
                }

                if signal not in evidence:
                    evidence.append(signal)

    return evidence
