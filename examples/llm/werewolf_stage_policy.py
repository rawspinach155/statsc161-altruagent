"""Stage-aware discussion policy for Werewolf V5.1.

Provides focused advisory instructions without
forcing a vote or generating messages directly.
"""

from __future__ import annotations

from examples.llm.werewolf_evidence import (
    extract_evidence,
)


def analyze_own_vote_proposals(
    sent_messages,
    parsed,
):

    proposals = []

    for message in sent_messages:

        # Private wolf plans are not public
        # voting proposals.
        if message.get("recipients"):
            continue

        signals = extract_evidence(
            message.get("content", ""),
            parsed["all_seats"],
        )

        for signal in signals:

            if signal["kind"] in {
                "proposal",
                "commitment",
            }:

                proposals.append({
                    "target": signal["target"],
                    "kind": signal["kind"],
                })

            elif signal["kind"] == "retraction":

                proposals = [
                    item
                    for item in proposals
                    if item["target"]
                    != signal["target"]
                ]

    return proposals


def build_stage_policy(
    parsed,
    communication,
    sent_messages,
    opportunity,
):

    opportunity = max(
        1,
        min(5, int(opportunity)),
    )

    remaining = 5 - opportunity

    urgent = communication.get(
        "urgent_endgame", False
    )

    viable = communication.get(
        "viable_vote_targets", []
    )

    proposals = analyze_own_vote_proposals(
        sent_messages,
        parsed,
    )

    last_target = (
        proposals[-1]["target"]
        if proposals
        else None
    )

    objectives = communication.get(
        "objectives", []
    )

    objective_kinds = {
        item["kind"]
        for item in objectives
    }

    private_coordination = (
        "private_wolf_coordination"
        in objective_kinds
    )

    # Urgent factual seer disclosure can
    # take priority over ordinary progression.

    if (
        "critical_seer_disclosure"
        in objective_kinds
    ):

        stage = "critical_disclosure"

        instruction = (
            "Consider revealing actionable verified "
            "results and proposing a specific vote. "
            "Do not invent investigation results."
        )

    elif (
        parsed["own_role"] == "wolf"
        and private_coordination
        and opportunity == 1
    ):

        stage = "private_coordination"

        instruction = (
            "Consider privately coordinating a "
            "specific viable voting target with "
            "a living teammate before public "
            "discussion progresses."
        )

    elif (
        urgent
        and viable
        and last_target is None
    ):

        stage = "urgent_vote_proposal"

        instruction = (
            "Faction defeat may be imminent. "
            "Prioritize proposing a defensible "
            "specific voting target and asking "
            "others to support it. If evidence "
            "is weak, describe the proposal as "
            "provisional rather than certain."
        )

    elif opportunity == 1:

        stage = "information_gathering"

        instruction = (
            "Ask a specific actionable question "
            "or address an existing claim. "
            "Avoid a generic greeting."
        )

    elif opportunity == 2:

        stage = "evidence_evaluation"

        instruction = (
            "Compare available evidence and "
            "identify a plausible voting target. "
            "Respond directly to new accusations "
            "or investigation claims."
        )

    elif last_target is None and viable:

        stage = "vote_proposal"

        instruction = (
            "Move beyond requesting opinions. "
            "When a defensible candidate exists, "
            "propose a specific vote and explain "
            "why. Invite particular players "
            "to support that proposal."
        )

    elif opportunity >= 3 and viable:

        stage = "coalition_coordination"

        instruction = (
            "Build support for a viable voting "
            "proposal. Respond to objections, "
            "request explicit commitments, "
            "or update your target if evidence "
            "has changed. Avoid repeating earlier "
            "questions or accusations."
        )

    else:

        stage = "reassess"

        instruction = (
            "Use new evidence to determine "
            "whether a useful contribution "
            "remains. Do not fabricate certainty "
            "or force an unsupported accusation."
        )

    if opportunity == 5:

        instruction += (
            " This is your final communication "
            "opportunity. If a useful voting "
            "proposal remains unstated, consider "
            "communicating it now instead of "
            "ending prematurely."
        )

    return {
        "stage": stage,

        "opportunity": opportunity,

        "remaining_after_this": remaining,

        "urgent": urgent,

        "viable_targets": viable,

        "previous_public_proposals": proposals,

        "latest_public_proposal": last_target,

        "instruction": instruction,

        "important": (
            "Saying 'we need to coordinate' is "
            "not itself a voting proposal. "
            "A proposal identifies a specific "
            "target. Change your position "
            "when new evidence warrants it."
        ),
    }
