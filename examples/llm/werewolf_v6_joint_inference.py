"""Village-side joint role inference for Werewolf V6.

Reuse the original exact role enumeration.
Expand public claim recognition and distinguish
claim attribution strength.

All public reports remain unverified soft evidence.
"""

from __future__ import annotations

import math

from collections import defaultdict

from examples.llm.werewolf_inference import (
    resolve_wolf_count,
    configuration_log_weight,
)

from examples.llm.werewolf_joint_inference import (
    public_state,
    enumerate_joint_worlds,
    role_probabilities,
    assess_claim_consistency,
)

from examples.llm.werewolf_v6_evidence import (
    extract_evidence,
)

from examples.llm.werewolf_evidence import (
    normalize_text,
)

from examples.llm.werewolf_v6_claim_constraints import (
    assess_claim_constraints,
)


# Experimental heuristic weights.
# These are not empirically calibrated likelihoods.

EXPLICIT_SEER_WEIGHT = 1.5
INVESTIGATION_PRESENCE_WEIGHT = 0.5
CORRECT_REPORT_WEIGHT = 1.5
INCORRECT_REPORT_WEIGHT = -5.0
CONFLICTING_REPORT_WEIGHT = -3.0

# Finite penalty for a mechanically inconsistent
# public investigation history.
INVALID_HISTORY_WEIGHT = -5.0

IMPLICIT_REPORT_STRENGTH = 0.5
EXPLICIT_REPORT_STRENGTH = 1.0


def report_strength(content, target):

    """Estimate attribution strength, not truthfulness."""

    import re

    text = normalize_text(content)

    implicit = re.compile(
        rf"^player\s*{target}\b"
        rf"\s+checked out as\b"
    )

    clauses = re.findall(
        r"[^.!?;]+[.!?;]?",
        text,
    )

    for clause in clauses:

        if implicit.match(clause.strip()):

            return IMPLICIT_REPORT_STRENGTH

    return EXPLICIT_REPORT_STRENGTH


def collect_role_claims(parsed, memory):

    claims = {}

    valid_seats = set(parsed["all_seats"])

    for message in memory.get_public_messages():

        sender = message["sender"]

        if sender not in valid_seats:
            continue

        signals = extract_evidence(
            message["content"],
            valid_seats,
        )

        for signal in signals:

            kind = signal["kind"]

            if kind not in {
                "explicit_seer_claim",
                "investigation_claim",
            }:
                continue

            target = signal["target"]

            if (
                kind == "investigation_claim"
                and target == sender
            ):
                continue

            profile = claims.setdefault(
                sender,
                {
                    "explicit_claim": False,
                    "investigations": defaultdict(set),
                    "report_strengths": {},
                    "sources": [],
                },
            )

            if kind == "explicit_seer_claim":

                profile["explicit_claim"] = True

            else:

                role = signal["claimed_role"]

                profile["investigations"][target].add(
                    role
                )

                strength = report_strength(
                    message["content"],
                    target,
                )

                strengths = profile[
                    "report_strengths"
                ].setdefault(target, {})

                # Repeated reports do not accumulate
                # additional independent evidence.
                strengths[role] = max(
                    strengths.get(role, 0.0),
                    strength,
                )

            source = message["message_id"]

            if source not in profile["sources"]:

                profile["sources"].append(source)

    constraints = assess_claim_constraints(
        parsed,
        memory,
    )

    result = {}

    for sender, profile in claims.items():

        result[sender] = {
            "explicit_claim": (
                profile["explicit_claim"]
            ),

            "investigations": {
                target: sorted(roles)

                for target, roles
                in profile["investigations"].items()
            },

            "report_strengths": (
                profile["report_strengths"]
            ),

            "sources": profile["sources"],

            "mechanical_assessment": constraints.get(
                sender,
                {
                    "mechanically_consistent": True,
                    "violations": [],
                },
            ),
        }

    return result


def claim_log_weight(world, claims):

    """Score public claims under one feasible role world."""

    seer = world["seer"]
    wolves = world["wolves"]

    profile = claims.get(seer)

    if not profile:
        return 0.0

    assessment = profile.get(
        "mechanical_assessment", {}
    )

    if not assessment.get(
        "mechanically_consistent", True
    ):

        # Do not reward mechanically impossible
        # investigation histories.
        #
        # Keep a finite likelihood because public
        # dialogue extraction is not infallible.

        return INVALID_HISTORY_WEIGHT

    score = 0.0

    if profile["explicit_claim"]:

        score += EXPLICIT_SEER_WEIGHT

    investigations = profile["investigations"]

    if investigations:

        strengths = [
            value

            for record in profile[
                "report_strengths"
            ].values()

            for value in record.values()
        ]

        score += (
            INVESTIGATION_PRESENCE_WEIGHT
            * max(strengths, default=1.0)
        )

    for target, roles in investigations.items():

        if len(roles) != 1:

            score += CONFLICTING_REPORT_WEIGHT
            continue

        reported = roles[0]

        strength = profile[
            "report_strengths"
        ].get(target, {}).get(reported, 1.0)

        actual = (
            "wolf"
            if target in wolves
            else "nonwolf"
        )

        if reported == actual:

            score += (
                CORRECT_REPORT_WEIGHT * strength
            )

        else:

            score += (
                INCORRECT_REPORT_WEIGHT * strength
            )

    return score


def calculate_world_weights(
    worlds,
    parsed,
    claims,
    *,
    use_vote_evidence=True,
    claim_strength=1.0,
):

    if not worlds:
        return []

    scores = []
    vote_cache = {}

    for world in worlds:

        wolves = world["wolves"]

        score = 0.0

        if use_vote_evidence:

            if wolves not in vote_cache:

                vote_cache[wolves] = (
                    configuration_log_weight(
                        wolves,
                        parsed,
                    )
                )

            score += vote_cache[wolves]

        score += (
            claim_strength
            * claim_log_weight(world, claims)
        )

        scores.append(score)

    maximum = max(scores)

    weights = [
        math.exp(value - maximum)
        for value in scores
    ]

    total = sum(weights)

    return [
        value / total
        for value in weights
    ]


def analyze_joint_inference(
    parsed,
    memory,
    *,
    claim_strength=1.0,
):

    initial_wolves = resolve_wolf_count(parsed)

    if initial_wolves is None:

        return {
            "available": False,
            "reason": "Unknown initial wolf count",
        }

    claims = collect_role_claims(
        parsed,
        memory,
    )

    public = public_state(parsed)

    private_worlds = enumerate_joint_worlds(
        parsed,
        initial_wolves,
    )

    public_worlds = enumerate_joint_worlds(
        public,
        initial_wolves,
    )

    if not private_worlds or not public_worlds:

        return {
            "available": False,
            "reason": (
                "No feasible joint role assignments"
            ),
        }

    private_weights = calculate_world_weights(
        private_worlds,
        parsed,
        claims,
        claim_strength=claim_strength,
    )

    public_weights = calculate_world_weights(
        public_worlds,
        public,
        claims,
        claim_strength=claim_strength,
    )

    private_probs = role_probabilities(
        private_worlds,
        private_weights,
        parsed["all_seats"],
    )

    public_probs = role_probabilities(
        public_worlds,
        public_weights,
        parsed["all_seats"],
    )

    return {
        "available": True,

        "private_world_count": len(private_worlds),

        "public_world_count": len(public_worlds),

        "private_probabilities": private_probs,

        "public_probabilities": public_probs,

        "claims": claims,

        "private_claim_assessments": (
            assess_claim_consistency(
                parsed,
                claims,
            )
        ),

        "public_claim_assessments": (
            assess_claim_consistency(
                public,
                claims,
            )
        ),

        "note": (
            "Public reports are uncertain soft evidence. "
            "Implicit reports receive less weight than "
            "explicit first-person reports. Repeated "
            "reports are not independent observations. "
            "Probabilities are heuristic estimates."
        ),
    }
