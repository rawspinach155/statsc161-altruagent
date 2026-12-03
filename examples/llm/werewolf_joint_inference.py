"""Joint wolf/seer inference for Werewolf V5.

Public claims are uncertain behavioral evidence.
Only verified observations impose hard constraints.

No additional LLM requests are required.
"""

from __future__ import annotations

import math

from copy import deepcopy
from collections import defaultdict

from examples.llm.werewolf_inference import (
    enumerate_configurations,
    configuration_log_weight,
    confirmed_roles,
    resolve_wolf_count,
)

from examples.llm.werewolf_evidence import (
    extract_evidence,
)


# ============================================================
# PUBLIC INFORMATION
# ============================================================

def public_state(parsed):

    """Remove knowledge that other players may not have."""

    result = deepcopy(parsed)

    result["own_seat"] = None
    result["own_role"] = "unknown"
    result["investigations"] = {}
    result["fellow_wolves"] = []

    return result


# ============================================================
# JOINT ROLE CONFIGURATIONS
# ============================================================

def enumerate_joint_worlds(
    parsed,
    initial_wolves,
):

    known = confirmed_roles(parsed)

    confirmed_seers = {
        seat
        for seat, role in known.items()
        if role == "seer"
    }

    if len(confirmed_seers) > 1:
        return []

    # An investigation identifying a nonwolf does
    # not necessarily establish their exact role.
    #
    # Keep such players eligible to be the seer
    # unless an exact role is independently known.

    exact_villagers = {
        seat
        for seat, record in parsed["dead"].items()
        if record["role"] == "villager"
    }

    if parsed["own_role"] == "villager":
        exact_villagers.add(parsed["own_seat"])

    worlds = []

    configurations = enumerate_configurations(
        parsed,
        initial_wolves,
    )

    for wolves in configurations:

        if confirmed_seers:

            candidates = confirmed_seers

        else:

            candidates = (
                set(parsed["all_seats"])
                - wolves
                - exact_villagers
            )

        for seer in sorted(candidates):

            if seer in wolves:
                continue

            worlds.append({
                "wolves": wolves,
                "seer": seer,
            })

    return worlds


# ============================================================
# COLLECT PUBLIC ROLE CLAIMS
# ============================================================

def collect_role_claims(
    parsed,
    memory,
    *,
    evidence_extractor=None,
):

    if evidence_extractor is None:
        evidence_extractor = extract_evidence

    claims = {}

    valid_seats = set(parsed["all_seats"])

    for message in memory.get_public_messages():

        sender = message["sender"]

        if sender not in valid_seats:
            continue

        evidence = evidence_extractor(
            message["content"],
            valid_seats,
        )

        for signal in evidence:

            kind = signal["kind"]

            if kind not in {
                "explicit_seer_claim",
                "investigation_claim",
            }:
                continue

            profile = claims.setdefault(
                sender,
                {
                    "explicit_claim": False,
                    "investigations": defaultdict(set),
                    "sources": [],
                },
            )

            if kind == "explicit_seer_claim":

                profile["explicit_claim"] = True

            elif kind == "investigation_claim":

                target = signal["target"]

                if target == sender:
                    continue

                profile["investigations"][target].add(
                    signal["claimed_role"]
                )

            source = message["message_id"]

            if source not in profile["sources"]:
                profile["sources"].append(source)

    result = {}

    for sender, profile in claims.items():

        result[sender] = {
            "explicit_claim": profile["explicit_claim"],

            "investigations": {
                target: sorted(roles)
                for target, roles
                in profile["investigations"].items()
            },

            "sources": profile["sources"],
        }

    return result


# ============================================================
# CLAIM CONSISTENCY
# ============================================================

def assess_claim_consistency(
    parsed,
    claims,
):

    known = confirmed_roles(parsed)

    assessments = {}

    for sender, profile in claims.items():

        contradictions = []

        confirmed_matches = []

        for target, roles in (
            profile["investigations"].items()
        ):

            if len(roles) > 1:

                contradictions.append({
                    "target": target,
                    "reason": "Conflicting reported results",
                })

            actual = known.get(target)

            if actual is None:
                continue

            actual_faction = (
                "wolf"
                if actual == "wolf"
                else "nonwolf"
            )

            for role in roles:

                record = {
                    "target": target,
                    "claimed": role,
                    "confirmed": actual_faction,
                }

                if role == actual_faction:

                    confirmed_matches.append(record)

                else:

                    contradictions.append(record)

        sender_role = known.get(sender)

        if sender_role in {"wolf", "villager"}:

            contradictions.append({
                "reason": (
                    "Claimant has a verified non-seer role"
                ),
                "confirmed_role": sender_role,
            })

        assessments[sender] = {
            "explicit_claim": profile["explicit_claim"],

            "investigation_count": len(
                profile["investigations"]
            ),

            "confirmed_matches": confirmed_matches,

            "contradictions": contradictions,
        }

    return assessments


# ============================================================
# SOFT EVIDENCE LIKELIHOOD
# ============================================================

def claim_log_weight(
    world,
    claims,
):

    """Heuristic evidence weights, not learned likelihoods."""

    score = 0.0

    wolves = world["wolves"]

    seer = world["seer"]

    for sender, profile in claims.items():

        if sender != seer:

            # A false claim can come from a wolf
            # or a non-seer villager.
            #
            # Do not automatically assume every
            # false claimant is a wolf.

            continue

        if profile["explicit_claim"]:
            score += 1.5

        investigations = profile["investigations"]

        if investigations:
            score += 0.5

        for target, roles in investigations.items():

            if len(roles) != 1:

                score -= 3.0

                continue

            reported_role = roles[0]

            actual_role = (
                "wolf"
                if target in wolves
                else "nonwolf"
            )

            if reported_role == actual_role:

                score += 1.5

            else:

                score -= 5.0

    return score


# ============================================================
# NORMALIZED WORLD WEIGHTS
# ============================================================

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

    log_weights = []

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

        score += claim_strength * claim_log_weight(
            world,
            claims,
        )

        log_weights.append(score)

    maximum = max(log_weights)

    weights = [
        math.exp(value - maximum)
        for value in log_weights
    ]

    total = sum(weights)

    return [
        value / total
        for value in weights
    ]


# ============================================================
# MARGINAL ROLE PROBABILITIES
# ============================================================

def role_probabilities(
    worlds,
    weights,
    seats,
):

    result = {
        seat: {
            "wolf": 0.0,
            "seer": 0.0,
            "villager": 0.0,
        }
        for seat in seats
    }

    for world, weight in zip(worlds, weights):

        for seat in seats:

            if seat in world["wolves"]:

                role = "wolf"

            elif seat == world["seer"]:

                role = "seer"

            else:

                role = "villager"

            result[seat][role] += weight

    return {
        seat: {
            role: min(1.0, max(0.0, probability))

            for role, probability in values.items()
        }

        for seat, values in result.items()
    }


# ============================================================
# COMPLETE ANALYSIS
# ============================================================

def analyze_joint_inference(
    parsed,
    memory,
    *,
    claim_strength=1.0,
    evidence_extractor=None,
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
        evidence_extractor=evidence_extractor,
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
            "reason": "No feasible joint role assignments",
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
            "Role constraints are based on verified "
            "information. Behavioral and claim weights "
            "are uncalibrated estimates. Public probabilities "
            "represent a shared-information approximation, "
            "not actual beliefs of other players."
        ),
    }
