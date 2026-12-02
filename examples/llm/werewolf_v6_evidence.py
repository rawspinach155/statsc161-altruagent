"""Expanded conservative evidence extraction for Werewolf V6.

All public claims remain unverified.
The original V5.3 extractor remains unchanged.

This module is intended for village-aligned analysis.
"""

from __future__ import annotations

import re

from examples.llm.werewolf_evidence import (
    extract_evidence as baseline_extract,
    normalize_text,
    normalize_claimed_role,
    safe_clause,
)


PLAYER = r"player\s*(?P<target>\d+)\b"

ROLE = (
    r"(?P<role>"
    r"non[- ]?wolf|werewolf|"
    r"villager|wolf|innocent|not a wolf"
    r")\b"
)

ARTICLE = r"(?:a\s+|an\s+)?"


# ============================================================
# EXPANDED INVESTIGATION CLAIMS
# ============================================================

INVESTIGATION_PATTERNS = [

    # I investigated Player0 and found them to be a wolf.
    re.compile(
        rf"^i\s+(?:have\s+)?"
        rf"(?:investigated|checked|inspected)\s+"
        rf"{PLAYER}\s+and\s+"
        rf"found\s+(?:them|him|her)\s+to be\s+"
        rf"{ARTICLE}{ROLE}"
    ),

    # I checked Player0 and can confirm they are a villager.
    re.compile(
        rf"^i\s+(?:have\s+)?"
        rf"(?:investigated|checked|inspected)\s+"
        rf"{PLAYER}\s+and\s+"
        rf"(?:can\s+)?confirm\s+(?:that\s+)?"
        rf"(?:they\s+are|he\s+is|she\s+is|"
        rf"they\s+were)\s+"
        rf"{ARTICLE}{ROLE}"
    ),

    # Player0 is confirmed wolf from my investigation.
    # Player1 is definitely a wolf based on my seer check.
    re.compile(
        rf"^{PLAYER}\s+(?:is|was)\s+"
        rf"(?:(?:confirmed|definitely)\s+)?"
        rf"{ARTICLE}{ROLE}\s+"
        rf"(?:from|based on|according to)\s+"
        rf"my\s+(?:seer\s+)?"
        rf"(?:investigation|check)"
    ),

    # Player0 is my investigated wolf.
    re.compile(
        rf"^{PLAYER}\s+(?:is|was)\s+"
        rf"my\s+(?:investigated|checked)\s+"
        rf"{ROLE}"
    ),

    # Player0 checked out as villager.
    # This is only an implicit investigation claim.
    re.compile(
        rf"^{PLAYER}\s+checked out as\s+"
        rf"{ARTICLE}{ROLE}"
    ),

]


EXPLICIT_SEER_PATTERN = re.compile(
    r"^as\s+(?:the\s+|a\s+)?seer\b"
)


EXTRA_PROPOSAL_PATTERN = re.compile(
    rf"^(?:let's|we should)\s+"
    rf"(?:all\s+)?"
    rf"(?:focus|unite|concentrate|rally|"
    rf"consolidate|coordinate)\s+"
    rf"our votes\s+(?:on|for|around)\s+"
    rf"{PLAYER}"
)


# Additional conservative filters for new patterns.

REPORTED_PATTERN = re.compile(
    r"\b(?:mentioned|reported|claimed|claims|"
    r"suggested|said|says|according to)\b"
)

UNCERTAINTY_PATTERN = re.compile(
    r"\b(?:maybe|perhaps|possibly|"
    r"hypothetically|pretend|"
    r"not sure|might be|could be)\b"
)

CONTRAST_PATTERN = re.compile(
    r"\b(?:but|however|although|except)\b"
)


def extract_evidence(content, valid_seats=None):

    text = normalize_text(content)

    allowed = (
        set(valid_seats)
        if valid_seats is not None
        else None
    )

    # Avoid attributing quoted statements
    # to the current speaker.
    if any(mark in text for mark in ('"', '“', '”')):
        return []

    # Preserve existing recognized signals.
    evidence = list(
        baseline_extract(content, valid_seats)
    )

    def add(kind, target=None, **extra):

        if (
            target is not None
            and allowed is not None
            and target not in allowed
        ):
            return

        record = {
            "kind": kind,
            "target": target,
            **extra,
        }

        if record not in evidence:
            evidence.append(record)

    clauses = re.findall(
        r"[^.!?;]+[.!?;]?",
        text,
    )

    for clause in clauses:

        clause = clause.strip()

        if not safe_clause(clause):
            continue

        if REPORTED_PATTERN.search(clause):
            continue

        if UNCERTAINTY_PATTERN.search(clause):
            continue

        if CONTRAST_PATTERN.search(clause):
            continue

        # "As Seer, I investigated ..."
        seer_prefix = EXPLICIT_SEER_PATTERN.match(
            clause
        )

        if seer_prefix:

            add("explicit_seer_claim")

            clause = clause[
                seer_prefix.end():
            ].lstrip(" ,:")

        for pattern in INVESTIGATION_PATTERNS:

            match = pattern.match(clause)

            if not match:
                continue

            # Reject trailing alternatives,
            # negations, and unsupported qualifiers.
            tail = clause[match.end():].strip()

            if tail not in {"", "."}:
                continue

            add(
                "investigation_claim",
                int(match.group("target")),
                claimed_role=normalize_claimed_role(
                    match.group("role")
                ),
            )

        proposal = EXTRA_PROPOSAL_PATTERN.match(
            clause
        )

        if proposal:

            tail = clause[
                proposal.end():
            ].strip()

            # Multiple alternative candidates
            # do not form one definite proposal.
            if re.search(
                r"\b(?:or|either)\b",
                tail,
            ):
                continue

            add(
                "proposal",
                int(proposal.group("target")),
                strength=0.55,
            )

    return evidence


def collect_vote_intentions(parsed, memory):

    """Track tentative voting intentions for today.

    Intentions describe expected voting behavior,
    not the target's actual alignment.
    """

    living = set(parsed["alive"])
    own = parsed["own_seat"]
    day = parsed["day"]

    latest = {}
    evidence_counts = {}

    for message in memory.get_public_messages():

        if message["day_first_observed"] != day:
            continue

        sender = message["sender"]

        if sender not in living or sender == own:
            continue

        signals = extract_evidence(
            message["content"],
            parsed["all_seats"],
        )

        strong_targets = {
            signal["target"]
            for signal in signals
            if signal["kind"] == "commitment"
        }

        if len(strong_targets) > 1:
            continue

        proposal_targets = {
            signal["target"]
            for signal in signals
            if signal["kind"] == "proposal"
        }

        for signal in signals:

            kind = signal["kind"]
            target = signal["target"]

            evidence_counts[kind] = (
                evidence_counts.get(kind, 0) + 1
            )

            if target not in living:
                continue

            if target == sender:
                continue

            if kind == "retraction":

                if (
                    sender in latest
                    and latest[sender]["target"] == target
                ):
                    del latest[sender]

                continue

            if kind not in {
                "commitment",
                "proposal",
                "tentative",
                "suspicion",
            }:
                continue

            if (
                kind == "proposal"
                and len(proposal_targets) > 1
            ):
                continue

            previous = latest.get(sender)

            if (
                previous
                and previous["kind"] == "commitment"
                and kind != "commitment"
            ):
                continue

            latest[sender] = {
                "target": target,
                "kind": kind,
                "strength": signal["strength"],
                "message_id": message["message_id"],
            }

    return {
        "intentions": latest,
        "evidence_counts": evidence_counts,
        "note": (
            "Public vote intentions are uncertain "
            "behavioral forecasts, not role evidence."
        ),
    }
