"""Evidence-aware strategy for villagers and seers."""

from __future__ import annotations


VILLAGE_GUIDANCE = """
VILLAGE EVIDENCE POLICY

Eliminate wolves, not merely any player.

Evidence priority: verified roles and private checks;
consistent investigation claims; actual voting history
and contradictions; then behavioral impressions.

Silence, hesitation, and delayed responses are weak
evidence. Never invent a justification for voting.

Voting utility is not wolf probability. Near-tied
numerical rankings do not establish guilt.

Evaluate plausible seer claimants before targeting
them. Unverified does not mean false. Check competing
claims and contradictions. Correct claims and votes
against wolves do not establish innocence.

Avoid eliminating confirmed nonwolves. Distinguish
actual votes from stated intentions.

Ask questions whose answers could change your vote.
Seek commitments from living players other than
yourself and the proposed target. Never ask a player
to support their own elimination.

State uncertainty when evidence is weak. Explain
meaningful changes to voting proposals.

Consider abstention only when its faction consequences
are preferable. Near parity, coordinate promptly.

SEER: Investigate relevant unknown players. Disclose
truthful results when they can prevent faction defeat
or imminent personal elimination. Other seer claims
are false but their speakers are not necessarily wolves.

This policy overrides conflicting generic stage advice.
"""


def build_village_policy(
    parsed,
    evidence,
    stage_policy,
):

    result = dict(stage_policy or {})

    opportunity = result.get(
        "opportunity", 1
    )

    urgent = evidence.get(
        "urgent_endgame", False
    )

    weak = evidence.get(
        "weak_vote_evidence", True
    )

    little_separation = evidence.get(
        "little_numerical_separation", False
    )

    verified_wolves = evidence.get(
        "verified_living_wolves", []
    )

    claimants = evidence.get(
        "plausible_seer_claimants", []
    )

    # Preserve urgent seer disclosure guidance.
    if result.get("stage") == "critical_disclosure":

        instruction = (
            "Consider disclosing actionable verified "
            "investigation results. Explain why the "
            "information matters for the current vote."
        )

        stage = "critical_disclosure"

    elif verified_wolves:

        stage = "verified_wolf_coordination"

        instruction = (
            "Prioritize coordinating against a verified "
            "living wolf. Evaluate which verified wolf "
            "can be eliminated most reliably. Request "
            "support from living players other than "
            "the elimination target."
        )

    elif urgent:

        stage = "critical_evidence_decision"

        instruction = (
            "Faction defeat may be imminent. Compare "
            "verified facts, seer claims, and voting "
            "history. Make a timely decision using "
            "the strongest available evidence. "
            "State uncertainty when necessary."
        )

    elif claimants and opportunity <= 2:

        stage = "investigation_claim_review"

        instruction = (
            "Clarify specific investigation results "
            "and assess their consistency with known "
            "facts. Do not assume the claimant is "
            "truthful or deceptive without evidence."
        )

    elif (
        weak
        and little_separation
        and opportunity <= 3
    ):

        stage = "discriminating_questions"

        instruction = (
            "There is little numerical separation "
            "between candidates. Ask a specific "
            "question that could distinguish suspects, "
            "clarify a claim, or reveal a contradiction. "
            "Do not invent a voting justification."
        )

    elif weak and little_separation:

        stage = "uncertain_vote_coordination"

        instruction = (
            "Time to coordinate is limited, but "
            "evidence remains weak. Compare credible "
            "alternatives, acknowledge uncertainty, "
            "and propose a target only with a defensible "
            "reason. Evaluate whether further discussion "
            "or abstention actually benefits your faction."
        )

    else:

        stage = result.get(
            "stage", "evidence_based_coordination"
        )

        instruction = result.get(
            "instruction",
            "Use verified facts and actual dialogue."
        )

    result["stage"] = stage

    result["instruction"] = instruction

    result["village_requirements"] = [
        "Do not treat silence alone as guilt.",
        "Distinguish claims from verified facts.",
        "Do not equate vote utility with wolf probability.",
        "Consider the cost of eliminating a plausible seer.",
        "Seek support from players other than the target.",
    ]

    return result
