"""Structured, conservative Werewolf dialogue extraction.

All extracted signals are unverified statements.
They are never equivalent to confirmed role information.
"""

from __future__ import annotations

import re


PLAYER = r"player\s*(\d+)\b"


def normalize_text(text):

    return (
        str(text or "")
        .replace("’", "'")
        .replace("‘", "'")
        .strip()
        .casefold()
    )


# ============================================================
# VOTING INTENTIONS
# ============================================================

COMMITMENT_PATTERNS = [
    rf"\bi\s+(?:will|plan to|intend to|"
    rf"am going to|am going to now)\s+"
    rf"vote\s+(?:for\s+)?{PLAYER}",

    rf"\bi'll\s+vote\s+(?:for\s+)?{PLAYER}",

    rf"\bi(?:'m| am)\s+voting\s+"
    rf"(?:for\s+)?{PLAYER}",

    rf"\bmy vote\s+(?:is|goes)\s+"
    rf"(?:to\s+|for\s+|on\s+)?{PLAYER}",
]


PROPOSAL_PATTERNS = [
    rf"\blet's\s+(?:all\s+)?"
    rf"(?:vote\s+(?:for\s+)?|eliminate\s+)"
    rf"{PLAYER}",

    rf"\bwe should\s+"
    rf"(?:vote\s+(?:for\s+)?|eliminate\s+)"
    rf"{PLAYER}",

    rf"\bi recommend\s+"
    rf"(?:voting\s+(?:for\s+)?|eliminating\s+)"
    rf"{PLAYER}",
]


# Additional patterns observed during live V5.1 gameplay.
LIVE_PROPOSAL_PATTERNS = [

    rf"\bi propose\s+(?:that\s+)?we\s+"
    rf"(?:all\s+)?vote\s+(?:for\s+)?{PLAYER}",

    rf"\bi propose\s+voting\s+"
    rf"(?:for\s+)?{PLAYER}",

    rf"\blet's\s+(?:all\s+)?"
    rf"(?:align|place|cast|lock in|consolidate|unify)"
    rf"\s+our votes\s+(?:on|for|around)\s+"
    rf"{PLAYER}",

    rf"\bwe should\s+"
    rf"(?:align|place|cast|consolidate|unify)"
    rf"\s+our votes\s+(?:on|for|around)\s+"
    rf"{PLAYER}",

    rf"\bi suggest\s+(?:that\s+)?we\s+"
    rf"vote\s+(?:for\s+)?{PLAYER}",
]

PROPOSAL_PATTERNS.extend(LIVE_PROPOSAL_PATTERNS)


TENTATIVE_PATTERNS = [
    rf"\bi(?:'m| am)\s+leaning\s+"
    rf"(?:toward|towards)\s+{PLAYER}",

    rf"\bi\s+(?:might|may|could)\s+"
    rf"vote\s+(?:for\s+)?{PLAYER}",

    rf"\bi(?:'m| am)\s+considering\s+"
    rf"voting\s+(?:for\s+)?{PLAYER}",
]


RETRACTION_PATTERNS = [
    rf"\bi\s+will not\s+vote\s+"
    rf"(?:for\s+)?{PLAYER}",

    rf"\bi\s+won't\s+vote\s+"
    rf"(?:for\s+)?{PLAYER}",

    rf"\bi(?:'m| am)\s+not\s+voting\s+"
    rf"(?:for\s+)?{PLAYER}",

    rf"\bi(?:'m| am)\s+no longer\s+voting\s+"
    rf"(?:for\s+)?{PLAYER}",
]


# ============================================================
# SUSPICIONS AND DEFENSES
# ============================================================

SUSPICION_PATTERNS = [
    rf"\bi\s+suspect\s+{PLAYER}",

    rf"\bi(?:'m| am)\s+suspicious of\s+{PLAYER}",

    rf"{PLAYER}\s+"
    rf"(?:might be|may be|could be|"
    rf"seems|looks|is)\s+"
    rf"(?:very\s+)?suspicious\b",

    rf"{PLAYER}\s+is\s+"
    rf"my\s+(?:main|strongest|top)\s+suspect\b",

    rf"\bi think\s+{PLAYER}\s+"
    rf"(?:might be|may be|could be|is)\s+"
    rf"(?:a\s+)?(?:wolf|werewolf)\b",
]


DEFENSE_PATTERNS = [
    rf"\bi\s+trust\s+{PLAYER}",

    rf"\bi\s+believe\s+{PLAYER}\s+"
    rf"(?:is|seems)\s+"
    rf"(?:innocent|trustworthy)\b",

    rf"{PLAYER}\s+"
    rf"(?:seems|looks)\s+"
    rf"(?:innocent|trustworthy)\b",

    rf"\bi\s+do not\s+suspect\s+{PLAYER}",

    rf"\bi\s+don't\s+suspect\s+{PLAYER}",
]


# ============================================================
# SEER CLAIMS AND INVESTIGATIONS
# ============================================================

SEER_CLAIM_PATTERN = re.compile(
    r"\b(?:i am|i'm|i claim to be)"
    r"\s+(?:the\s+|a\s+)?seer\b"
)


INVESTIGATION_PATTERN = re.compile(
    r"\bi\s+(?:have\s+)?"
    r"(?:investigated|checked|inspected)\s+"
    r"(?P<targets>"
    r"player\s*\d+"
    r"(?:\s*(?:,|and|, and)\s*"
    r"player\s*\d+)*"
    r")"
    r"[\s,.]*"
    r"(?:and\s+)?"
    r"(?:found\s+(?:that\s+)?)?"
    r"(?:they\s+(?:are|were|is|was)\s+|"
    r"both\s+(?:are|were)\s+|"
    r"all\s+(?:are|were)\s+|"
    r"(?:is|was|are|were)\s+)"
    r"(?:a\s+)?"
    r"(?P<role>"
    r"non[- ]?wolves|non[- ]?wolf|"
    r"werewolves|werewolf|"
    r"villagers|villager|"
    r"wolves|wolf|"
    r"innocent|not a wolf"
    r")\b"
)


DIRECT_REPORT_PATTERN = re.compile(
    rf"\b(?:my investigation|my check)"
    rf"\s+(?:shows|showed|revealed)"
    rf"\s+(?:that\s+)?{PLAYER}"
    rf"\s+(?:is|was)\s+(?:a\s+)?"
    rf"(wolf|werewolf|villager|nonwolf|innocent)\b"
)


# ============================================================
# CONSERVATIVE CONTEXT FILTERING
# ============================================================

CONDITIONAL_PATTERN = re.compile(
    r"\b(?:if|unless|assuming|supposing)\b"
)


REPORTED_SPEECH_PATTERN = re.compile(
    r"\b(?:said|says|claimed|claims|"
    r"told me|quoted|according to)\b"
)


def safe_clause(text):

    if CONDITIONAL_PATTERN.search(text):
        return False

    if REPORTED_SPEECH_PATTERN.search(text):
        return False

    # Do not extract intentions from questions.
    if "?" in text:
        return False

    # Avoid quoted instructions or quoted claims.
    if '"' in text or "“" in text or "”" in text:
        return False

    return True


def normalize_claimed_role(role):

    role = role.casefold()

    if role in {
        "wolf",
        "wolves",
        "werewolf",
        "werewolves",
    }:

        return "wolf"

    # A claimed villager result means nonwolf
    # for faction inference purposes.
    return "nonwolf"


def find_targets(text, patterns):

    found = []

    for pattern in patterns:

        for match in re.finditer(pattern, text):

            found.append((
                match.start(),
                int(match.group(1)),
            ))

    return sorted(set(found))


# ============================================================
# MAIN EXTRACTION FUNCTION
# ============================================================

def extract_evidence(content, valid_seats=None):

    text = normalize_text(content)

    allowed = (
        set(valid_seats)
        if valid_seats is not None
        else None
    )

    def valid(seat):

        return allowed is None or seat in allowed

    evidence = []

    def add(kind, seat=None, **extra):

        if seat is not None and not valid(seat):
            return

        record = {
            "kind": kind,
            "target": seat,
            **extra,
        }

        if record not in evidence:
            evidence.append(record)

    # Split major clauses while preserving whether
    # each clause ends with a question mark.
    clauses = re.findall(
        r"[^.!?;]+[.!?;]?",
        text,
    )

    for clause in clauses:

        clause = clause.strip()

        if not safe_clause(clause):
            continue

        events = []

        pattern_groups = [
            ("commitment", COMMITMENT_PATTERNS, 0.80),
            ("proposal", PROPOSAL_PATTERNS, 0.55),
            ("tentative", TENTATIVE_PATTERNS, 0.40),
            ("retraction", RETRACTION_PATTERNS, 0.0),
            ("suspicion", SUSPICION_PATTERNS, 0.25),
            ("defense", DEFENSE_PATTERNS, 0.0),
        ]

        for kind, patterns, strength in pattern_groups:

            for position, target in find_targets(
                clause,
                patterns,
            ):

                events.append((
                    position,
                    kind,
                    target,
                    strength,
                ))

        for _, kind, target, strength in sorted(
            events
        ):

            add(
                kind,
                target,
                strength=strength,
            )

        if SEER_CLAIM_PATTERN.search(clause):

            add("explicit_seer_claim")

        for match in INVESTIGATION_PATTERN.finditer(
            clause
        ):

            targets = [
                int(value)
                for value in re.findall(
                    PLAYER,
                    match.group("targets"),
                )
            ]

            claimed_role = normalize_claimed_role(
                match.group("role")
            )

            for target in targets:

                add(
                    "investigation_claim",
                    target,
                    claimed_role=claimed_role,
                )

        for match in DIRECT_REPORT_PATTERN.finditer(
            clause
        ):

            add(
                "investigation_claim",
                int(match.group(1)),
                claimed_role=normalize_claimed_role(
                    match.group(2)
                ),
            )

    return evidence


# ============================================================
# CURRENT VOTING INTENTIONS
# ============================================================

def collect_vote_intentions(parsed, memory):

    living = set(parsed["alive"])

    own_seat = parsed["own_seat"]

    day = parsed["day"]

    latest = {}

    evidence_counts = {}

    for message in memory.get_public_messages():

        if message["day_first_observed"] != day:
            continue

        sender = message["sender"]

        if sender not in living or sender == own_seat:
            continue

        signals = extract_evidence(
            message["content"],
            parsed["all_seats"],
        )

        # A message with multiple competing targets
        # is not a definite voting intention.
        strong_targets = {
            signal["target"]
            for signal in signals
            if signal["kind"] == "commitment"
        }

        if len(strong_targets) > 1:
            continue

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

            previous = latest.get(sender)

            # A weak suspicion should not overwrite
            # a previously expressed firm commitment.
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
            "Extracted voting intentions are tentative "
            "interpretations of untrusted player dialogue."
        ),
    }
