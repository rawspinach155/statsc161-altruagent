"""Adaptive communication guidance for Werewolf V5.

Produces strategic objectives, not scripted messages.
The LLM remains responsible for what to communicate.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.werewolf_evidence import (
    collect_vote_intentions,
    extract_evidence,
)


def analyze_communication(
    parsed,
    memory,
    joint_analysis,
    voting_analysis,
    role_strategy,
    sent_messages=None,
):

    sent_messages = sent_messages or []

    own = parsed["own_seat"]
    role = parsed["own_role"]
    day = parsed["day"]
    living = set(parsed["alive"])

    public_today = [
        message
        for message in memory.get_public_messages()
        if message["day_first_observed"] == day
    ]

    other_messages = [
        message
        for message in public_today
        if message["sender"] != own
    ]

    active_speakers = {
        message["sender"]
        for message in other_messages
        if message["sender"] in living
    }

    intentions = collect_vote_intentions(
        parsed,
        memory,
    )["intentions"]

    support = defaultdict(float)

    for intention in intentions.values():

        support[intention["target"]] += (
            intention["strength"]
        )

    endgame = role_strategy.get(
        "endgame", {}
    )

    urgent = (
        endgame.get("parity_gap", 999) <= 2
        or endgame.get(
            "no_elimination_streak", 0
        ) >= 2
    )

    objectives = []

    def add_objective(
        kind,
        priority,
        guidance,
        targets=None,
    ):

        objectives.append({
            "kind": kind,
            "priority": priority,
            "guidance": guidance,
            "targets": targets or [],
        })

    # --------------------------------------------------------
    # RESPOND TO ACCUSATIONS AGAINST US
    # --------------------------------------------------------

    accusers = set()

    for message in other_messages:

        sender = message["sender"]

        if sender not in living:
            continue

        signals = extract_evidence(
            message["content"],
            parsed["all_seats"],
        )

        if any(
            signal["target"] == own
            and (
                signal["kind"] in {
                    "commitment",
                    "proposal",
                    "tentative",
                    "suspicion",
                }
                or (
                    signal["kind"]
                    == "investigation_claim"
                    and signal.get("claimed_role")
                    == "wolf"
                )
            )
            for signal in signals
        ):

            accusers.add(sender)

    if accusers:

        add_objective(
            "respond_to_suspicion",
            85,
            "Address the actual accusation with "
            "specific reasoning. Do not merely "
            "claim innocence or counteraccuse.",
            sorted(accusers),
        )

    # --------------------------------------------------------
    # PRIVATE WOLF COORDINATION
    # --------------------------------------------------------

    teammates = (
        set(parsed["fellow_wolves"])
        & living
    ) - {own}

    private_sent = [
        message
        for message in sent_messages
        if message.get("recipients")
    ]

    if role == "wolf" and teammates:

        if not private_sent:

            add_objective(
                "private_wolf_coordination",
                95 if urgent else 80,
                "Consider privately agreeing on "
                "a viable voting target with a "
                "living teammate. Never reveal "
                "wolf identities publicly.",
                sorted(teammates),
            )

    # --------------------------------------------------------
    # SEER DISCLOSURE
    # --------------------------------------------------------

    disclosure = role_strategy.get(
        "seer_disclosure_analysis", {}
    )

    unrevealed_wolves = disclosure.get(
        "unrevealed_wolf_results", []
    )

    unrevealed_nonwolves = disclosure.get(
        "unrevealed_nonwolf_results", []
    )

    if role == "seer":

        if urgent and (
            unrevealed_wolves
            or unrevealed_nonwolves
        ):

            add_objective(
                "critical_seer_disclosure",
                100,
                "Consider revealing truthful, "
                "actionable investigation results "
                "to prevent faction defeat. "
                "Coordinate around a viable target.",
                unrevealed_wolves
                + unrevealed_nonwolves,
            )

        elif unrevealed_wolves:

            add_objective(
                "consider_seer_disclosure",
                75,
                "Evaluate whether revealing a "
                "confirmed wolf will improve "
                "the village's ability to "
                "coordinate an elimination.",
                unrevealed_wolves,
            )

    # --------------------------------------------------------
    # CLAIM CLARIFICATION
    # --------------------------------------------------------

    claims = joint_analysis.get(
        "claims", {}
    )

    living_claimants = [
        seat
        for seat in claims
        if seat in living and seat != own
    ]

    if living_claimants and role != "wolf":

        add_objective(
            "clarify_role_claims",
            75,
            "Clarify reported investigation results "
            "and timing. Compare claims against "
            "verified information. Do not assume "
            "a claimant is truthful.",
            living_claimants,
        )

    # --------------------------------------------------------
    # COALITION BUILDING
    # --------------------------------------------------------

    rankings = voting_analysis.get(
        "rankings", []
    )

    viable_targets = []

    if joint_analysis.get("available"):

        private = joint_analysis[
            "private_probabilities"
        ]

        if rankings:

            best_utility = rankings[0][
                "faction_utility"
            ]

            for row in rankings:

                target = row["vote_target"]

                if target is None:
                    continue

                if target not in living:
                    continue

                probability = private[target][
                    "wolf"
                ]

                # Avoid recommending a confirmed
                # nonwolf as a village-side suspect,
                # or a known teammate as a routine
                # wolf elimination target.
                if (
                    role != "wolf"
                    and probability <= 1e-9
                ):
                    continue

                if (
                    role == "wolf"
                    and target in teammates
                ):
                    continue

                if (
                    best_utility
                    - row["faction_utility"]
                    > 0.20
                ):
                    continue

                viable_targets.append(target)

                if len(viable_targets) >= 3:
                    break

    if viable_targets and (
        urgent
        or intentions
        or sent_messages
    ):

        add_objective(
            "coordinate_vote",
            100 if urgent else 70,
            "Identify a defensible voting target, "
            "state your proposed vote clearly, "
            "and ask undecided players whether "
            "they will support it. Treat modeled "
            "vote outcomes as uncertain.",
            viable_targets,
        )

    # --------------------------------------------------------
    # TARGETED INFORMATION GATHERING
    # --------------------------------------------------------

    undecided = sorted(
        living - {own} - set(intentions)
    )

    if undecided:

        add_objective(
            "gather_information",
            60 if not intentions else 40,
            "Ask a specific player for their "
            "strongest suspect and supporting "
            "evidence. Avoid generic greetings "
            "or repeating questions already asked.",
            undecided[:5],
        )

    if not objectives:

        add_objective(
            "reassess_discussion",
            20,
            "Determine whether a new message "
            "could materially help your faction.",
        )

    objectives.sort(
        key=lambda row: row["priority"],
        reverse=True,
    )

    # Ending early is irreversible under our
    # current messaging interface. Encourage
    # meaningful participation when evidence is
    # still scarce, without forcing five messages.

    sparse_discussion = (
        len(other_messages)
        < min(4, max(1, len(living) - 1))
    )

    minimum_useful_messages = (
        2 if len(living) >= 3 else 1
    )

    should_continue = (
        len(sent_messages)
        < minimum_useful_messages
        and (
            sparse_discussion
            or urgent
        )
    )

    return {
        "objectives": objectives[:5],

        "urgent_endgame": urgent,

        "visible_other_messages_today": len(
            other_messages
        ),

        "active_other_speakers": len(
            active_speakers
        ),

        "sent_messages_today": len(
            sent_messages
        ),

        "remaining_message_capacity": max(
            0, 5 - len(sent_messages)
        ),

        "undecided_players": undecided,

        "modeled_vote_support": dict(support),

        "viable_vote_targets": viable_targets,

        "sparse_discussion": sparse_discussion,

        "recommend_continued_discussion": (
            should_continue
        ),

        "note": (
            "Objectives are advisory and private. "
            "Never publish this analysis directly. "
            "Use messages to advance faction goals, "
            "not merely satisfy a message count. "
            "Respect time and legal message limits."
        ),
    }
