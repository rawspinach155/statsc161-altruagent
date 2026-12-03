"""Adaptive village communication for Werewolf V6.1.

Preserves V6 inference and critical role objectives.
Adds opportunity-aware discussion progression,
provisional voting proposals and coalition building.

All recommendations remain advisory.
"""

from __future__ import annotations

from examples.llm.werewolf_v6_communication import (
    build_v6_communication,
)

from examples.llm.werewolf_v6_evidence import (
    collect_vote_intentions,
)


CRITICAL_OBJECTIVES = {
    "communicate_verified_wolf",
    "coordinate_verified_wolf",
    "consider_emergency_disclosure",
    "evaluate_threatened_seer",
    "challenge_inconsistent_claim",
}

REPLACED_OBJECTIVES = {
    "clarify_before_campaigning",
    "urgent_provisional_decision",
    "test_and_build_support",
    "evidence_supported_campaign",
    "verified_target",
    "seek_specific_support",
    "reassess_previous_proposal",
    "final_useful_message",
}


def choose_provisional_target(
    parsed,
    decision,
    intentions,
    previous=None,
):

    living = set(parsed["alive"])

    own = parsed["own_seat"]

    excluded = (
        {own}
        | set(decision.get("confirmed_nonwolves", []))
        | set(decision.get("credible_seer_claimants", []))
    )

    eligible = living - excluded

    confirmed = sorted(
        eligible
        & set(decision.get("confirmed_wolves", []))
    )

    if confirmed:

        return confirmed[0]

    campaign = decision.get("campaign_target")

    if campaign in eligible:

        return campaign

    near_optimal = set(
        decision.get("near_optimal_votes", [])
    )

    candidates = [

        row

        for row in decision.get(
            "suspect_rankings", []
        )

        if row["seat"] in eligible
        and row["seat"] in near_optimal
    ]

    if not candidates:

        # Do not force a provisional proposal
        # when no suitable alternative exists.

        return None

    def score(row):

        seat = row["seat"]

        support = sum(
            float(item.get("strength", 0.0))

            for sender, item in intentions.items()

            if sender in living
            and sender != own
            and sender != seat
            and item.get("target") == seat
        )

        return (

            support,

            row.get(
                "wolf_probability", 0.0
            ),

            int(seat == previous),

            row.get(
                "robust_voting_utility", 0.0
            ),

            -seat,
        )

    candidates.sort(
        key=score,
        reverse=True,
    )

    return candidates[0]["seat"]


def build_v61_communication(
    parsed,
    memory,
    decision,
    joint,
    opportunity,
    sent_messages=None,
):

    sent_messages = sent_messages or []

    base = build_v6_communication(
        parsed,
        memory,
        decision,
        joint,
        opportunity,
        sent_messages=sent_messages,
    )

    if not base.get("available"):

        return base

    opportunity = base["opportunity"]

    urgent = base["urgent"]

    own = parsed["own_seat"]

    living = set(parsed["alive"])

    campaign = base["campaign_target"]

    previous = base["latest_public_proposal"]

    intentions = collect_vote_intentions(
        parsed,
        memory,
    )["intentions"]

    provisional = choose_provisional_target(
        parsed,
        decision,
        intentions,
        previous=previous,
    )

    target = provisional

    # Preserve role-critical and defensive
    # objectives from the original V6 policy.

    objectives = [

        dict(item)

        for item in base["objectives"]

        if item["kind"]
        not in REPLACED_OBJECTIVES
    ]

    def add(
        kind,
        priority,
        instruction,
        targets=None,
    ):

        objectives.append({

            "kind": kind,

            "priority": priority,

            "instruction": instruction,

            "targets": targets or [],
        })

    # ----------------------------------------
    # Track previously sent public messages.
    # ----------------------------------------

    previous_messages = [

        item.get("content", "")

        for item in sent_messages

        if not item.get("recipients")
        and item.get(
            "day", parsed["day"]
        ) == parsed["day"]
    ]

    previous_questions = [

        message

        for message in previous_messages

        if "?" in message
    ]

    # ----------------------------------------
    # Select the ordinary discussion stage.
    # ----------------------------------------

    if urgent:

        stage = "urgent_coordination"

        instruction = (
            "Faction defeat may be imminent. "
            "Do not spend another opportunity on "
            "generic information gathering. "
            "Use verified evidence when available. "
            "Otherwise compare defensible provisional "
            "options and seek concrete commitments."
        )

        priority = 98

    elif opportunity == 1:

        stage = "targeted_information_gathering"

        instruction = (
            "Ask one focused question or address "
            "a specific existing claim. If discussion "
            "is empty, invite particular players to "
            "state their initial voting positions. "
            "Avoid a generic greeting."
        )

        priority = 80

    elif opportunity == 2:

        stage = "evaluate_and_narrow"

        instruction = (
            "Evaluate actual dialogue, role claims "
            "and historical votes. Identify what "
            "would distinguish the leading options. "
            "Do not repeat your opening question. "
            "If a credible lead already exists, "
            "begin discussing a specific vote."
        )

        priority = 85

    elif opportunity == 3:

        stage = "provisional_vote_proposal"

        instruction = (
            "Move beyond asking for information. "
            "When a defensible target is available, "
            "propose a provisional vote and explain "
            "the actual evidence or coordination "
            "reason. Acknowledge uncertainty. "
            "Do not present popularity or small "
            "simulation differences as proof of guilt."
        )

        priority = 90

    elif opportunity == 4:

        stage = "coalition_coordination"

        instruction = (
            "Seek explicit support for a viable "
            "voting proposal from specific players. "
            "Respond to concrete objections. "
            "If your earlier position has changed, "
            "explain what new evidence changed it. "
            "Do not interrogate the same suspect "
            "again without a meaningful new reason."
        )

        priority = 93

    else:

        stage = "finalize_or_correct"

        instruction = (
            "Use this final opportunity for a useful "
            "vote commitment, a correction, a verified "
            "investigation result, or a concrete "
            "coalition request. Prefer a useful final "
            "position over a repeated question. "
            "If no useful contribution remains, end."
        )

        priority = 95

    add(
        stage,
        priority,
        instruction,
        [target] if target is not None else [],
    )

    # ----------------------------------------
    # Treat provisional and evidential targets
    # differently.
    # ----------------------------------------

    if target is not None:

        if (
            target == campaign
            or target in decision.get(
                "confirmed_wolves", []
            )
        ):

            add(
                "evidence_supported_target",
                94,
                "The existing evidence analysis "
                "identified this campaign target. "
                "Use the actual supporting evidence "
                "and explain its uncertainty.",
                [target],
            )

        elif opportunity >= 3 or urgent:

            add(
                "provisional_target_not_proof",
                92,
                "This candidate is a coordination "
                "option, not a confirmed suspect. "
                "Evaluate actual dialogue and voting "
                "history before advocating elimination. "
                "You may choose a better-supported "
                "legal alternative.",
                [target],
            )

    # ----------------------------------------
    # Identify players whose support matters.
    # Never solicit support from the proposed
    # target or a confirmed wolf.
    # ----------------------------------------

    excluded_supporters = (

        {own}

        | set(
            decision.get("confirmed_wolves", [])
        )
    )

    if target is not None:

        excluded_supporters.add(target)

    supporters = sorted(

        sender

        for sender, item in intentions.items()

        if sender in living
        and sender not in excluded_supporters
        and item.get("target") == target
        and item.get("kind") == "commitment"
    )

    undecided = sorted(
        living
        - excluded_supporters
        - set(supporters)
        - {
            sender
            for sender, item in intentions.items()
            if item.get("target") != target
        }
    )

    competing = sorted(

        sender

        for sender, item in intentions.items()

        if sender in living
        and sender not in excluded_supporters
        and item.get("target") != target
    )

    if (
        target is not None
        and (opportunity >= 3 or urgent)
    ):

        request_targets = (
            undecided + competing
        )[:4]

        if request_targets:

            add(
                "request_explicit_commitments",
                91,
                "Ask specific players whether they "
                "will vote for the proposed target. "
                "A general request for opinions is "
                "not a coalition commitment. "
                "Address their existing concerns.",
                request_targets,
            )

    # ----------------------------------------
    # Reduce repetitive questioning.
    # ----------------------------------------

    if previous_questions:

        add(
            "avoid_repeated_questioning",
            89 if opportunity <= 2 else 94,
            "You have already asked questions "
            "this discussion. Do not merely "
            "rephrase an unanswered question. "
            "Unless new information warrants "
            "a follow-up, change your objective "
            "to evaluation, proposing a vote, "
            "or requesting concrete support.",
        )

    if (
        previous is not None
        and target is not None
        and previous != target
    ):

        add(
            "explain_changed_position",
            96,
            "Your suggested target differs from "
            "your earlier public proposal. "
            "Explain the new information or "
            "coordination reason. Do not "
            "change positions without explanation.",
            [previous, target],
        )

    # ----------------------------------------
    # Critical objectives override ordinary
    # progression.
    # ----------------------------------------

    critical = [

        item

        for item in objectives

        if item["kind"] in CRITICAL_OBJECTIVES
    ]

    if critical:

        highest = max(
            critical,
            key=lambda item: item["priority"],
        )

        stage = highest["kind"]

        for item in critical:

            item["priority"] = (
                max(105, item["priority"] + 10)
            )

    # Preserve a hidden seer's privacy even
    # while encouraging ordinary coordination.

    for item in objectives:

        if item["kind"] == "preserve_hidden_seer":

            item["priority"] = max(
                item["priority"], 97
            )

    objectives.sort(
        key=lambda item: item["priority"],
        reverse=True,
    )

    return {

        **base,

        "stage": stage,

        "provisional_target": provisional,

        "recommended_discussion_target": target,

        "target_is_evidence_supported": (
            target is not None
            and (
                target == campaign
                or target in decision.get(
                    "confirmed_wolves", []
                )
            )
        ),

        "existing_supporters": supporters,

        "undecided_players": undecided,

        "competing_voters": competing,

        "previous_public_questions": (
            previous_questions[-5:]
        ),

        "previous_public_message_count": (
            len(previous_messages)
        ),

        "objectives": objectives[:8],

        "instruction": (
            "Prioritize critical role objectives, "
            "then follow the adaptive discussion "
            "stage. Preserve uncertainty but do not "
            "remain indefinitely in information "
            "gathering. A provisional proposal is "
            "not evidence of guilt. Do not fabricate "
            "facts or reveal private analytical "
            "information unnecessarily. "
            "Continue only while useful contributions "
            "remain. Before ending, consider whether "
            "a concrete commitment, correction, or "
            "role-critical message is still needed. "
            "The final decision belongs to the LLM."
        ),
    }
