"""Evidence-aware village communication for Werewolf V6.

Provides advisory objectives, not forced messages.
"""

from __future__ import annotations

from examples.llm.werewolf_v6_evidence import (
    extract_evidence,
    collect_vote_intentions,
)


def build_v6_communication(
    parsed,
    memory,
    decision,
    joint,
    opportunity,
    sent_messages=None,
):

    if not decision.get("available"):
        return {
            "available": False,
            "reason": "Decision analysis unavailable",
        }

    if parsed["own_role"] not in {"villager", "seer"}:
        return {
            "available": False,
            "reason": "Village-side policy only",
        }

    sent_messages = sent_messages or []

    opportunity = max(1, min(5, int(opportunity)))

    own = parsed["own_seat"]
    living = set(parsed["alive"])
    day = parsed["day"]

    urgent = decision["urgent"]
    campaign = decision["campaign_target"]

    intentions = collect_vote_intentions(
        parsed,
        memory,
    )["intentions"]

    claims = joint.get("claims", {})

    objectives = []

    def add(kind, priority, instruction, targets=None):

        objectives.append({
            "kind": kind,
            "priority": priority,
            "instruction": instruction,
            "targets": targets or [],
        })

    # --------------------------------------------
    # IDENTIFY ACTIVE VOTING PRESSURE
    # --------------------------------------------

    pressure = {}

    for sender, intention in intentions.items():

        target = intention["target"]

        if intention["kind"] not in {
            "commitment", "proposal", "tentative"
        }:
            continue

        pressure.setdefault(target, []).append(sender)

    protected = set(
        decision["credible_seer_claimants"]
    )

    threatened_claimants = sorted(
        seat for seat in protected
        if pressure.get(seat)
    )

    if threatened_claimants:

        add(
            "evaluate_threatened_seer",
            95,
            "Challenge unsupported elimination "
            "attempts against plausible seer claimants. "
            "Examine timing, contradictions, and "
            "alternative suspects. Do not assume "
            "the claimant is truthful or immune.",
            threatened_claimants,
        )

    # --------------------------------------------
    # REVIEW MECHANICALLY INVALID CLAIMS
    # --------------------------------------------

    invalid_claimants = []

    for seat, profile in claims.items():

        if seat not in living or seat == own:
            continue

        assessment = profile.get(
            "mechanical_assessment", {}
        )

        if not assessment.get(
            "mechanically_consistent", True
        ):
            invalid_claimants.append(seat)

    if invalid_claimants:

        add(
            "challenge_inconsistent_claim",
            90,
            "Ask the claimant to explain the "
            "specific mechanical inconsistency. "
            "An impossible report deserves scrutiny "
            "but does not independently prove wolf alignment.",
            sorted(invalid_claimants),
        )

    # --------------------------------------------
    # SEER DISCLOSURE
    # --------------------------------------------

    if parsed["own_role"] == "seer":

        investigations = parsed["investigations"]

        own_claim = claims.get(own, {})

        reported = own_claim.get(
            "investigations", {}
        )

        already_exposed = bool(
            own_claim.get("explicit_claim")
            or reported
        )

        known_wolves = sorted(
            seat
            for seat, role in investigations.items()
            if seat in living and role == "wolf"
        )

        unreported_wolves = [
            seat for seat in known_wolves
            if "wolf" not in reported.get(seat, [])
        ]

        threatened = bool(pressure.get(own))

        if unreported_wolves:

            add(
                "communicate_verified_wolf",
                110 if urgent or threatened
                or already_exposed else 100,
                "Consider clearly reporting your "
                "actual verified wolf result and "
                "organizing support for that elimination. "
                "If near parity, under voting pressure, "
                "or already exposed, prioritize disclosure. "
                "Never invent an investigation.",
                unreported_wolves,
            )

        elif known_wolves:

            add(
                "coordinate_verified_wolf",
                100,
                "Use previously disclosed verified "
                "results to address objections and "
                "obtain concrete voting commitments. "
                "Do not repeat the same accusation "
                "without adding useful reasoning.",
                known_wolves,
            )

        if (
            not already_exposed
            and not known_wolves
            and not urgent
            and not threatened
        ):

            add(
                "preserve_hidden_seer",
                85,
                "Avoid exposing your identity solely "
                "to share low-value information. "
                "Reassess if elimination pressure "
                "or faction danger increases.",
            )

        if (urgent or threatened) and not already_exposed:

            add(
                "consider_emergency_disclosure",
                105,
                "Consider revealing truthful investigation "
                "results before elimination or imminent "
                "faction defeat. Include only actual "
                "private investigations.",
            )

    # --------------------------------------------
    # RESPOND TO DIRECT ACCUSATIONS
    # --------------------------------------------

    accusers = set()

    for message in memory.get_public_messages():

        sender = message["sender"]

        if sender == own or sender not in living:
            continue

        if message.get("day_first_observed") != day:
            continue

        signals = extract_evidence(
            message["content"],
            parsed["all_seats"],
        )

        if any(
            signal["target"] == own
            and (
                signal["kind"] in {
                    "suspicion", "proposal",
                    "commitment", "tentative"
                }
                or (
                    signal["kind"] == "investigation_claim"
                    and signal.get("claimed_role") == "wolf"
                )
            )
            for signal in signals
        ):
            accusers.add(sender)

    if accusers:

        add(
            "answer_specific_accusation",
            85,
            "Respond to the actual accusation. "
            "Explain relevant observations and "
            "avoid unsupported counteraccusations.",
            sorted(accusers),
        )

    # --------------------------------------------
    # EVIDENCE-BASED CAMPAIGN SELECTION
    # --------------------------------------------

    quality = None

    if campaign is not None:

        row = next(
            item
            for item in decision["suspect_rankings"]
            if item["seat"] == campaign
        )

        quality = row["evidence_quality"]

        if quality == "confirmed":

            stage = "verified_target"

            instruction = (
                "Prioritize eliminating the verified wolf. "
                "Build support using information you can "
                "appropriately disclose."
            )

        elif quality == "strong":

            stage = "evidence_supported_campaign"

            instruction = (
                "Organize support for the strongest "
                "defensible suspect. Explain the "
                "evidence and its uncertainty. "
                "Address competing explanations."
            )

        else:

            stage = "test_and_build_support"

            instruction = (
                "Test the suspect's defense and assess "
                "the credibility of investigation reports. "
                "Seek conditional support rather than "
                "claiming certainty."
            )

        add(
            stage,
            95 if urgent else 80,
            instruction,
            [campaign],
        )

    elif urgent:

        stage = "urgent_provisional_decision"

        add(
            stage,
            100,
            "Faction defeat may be imminent. "
            "Compare actual evidence with robust "
            "voting outcomes. Seek a timely, "
            "defensible provisional decision. "
            "Do not invent evidence.",
        )

    else:

        stage = "clarify_before_campaigning"

        add(
            stage,
            80,
            "No suspect is sufficiently differentiated. "
            "Clarify conflicting reports and ask "
            "specific questions. Do not invent an "
            "accusation from a small simulation-score "
            "difference or a popular vote.",
        )

    # --------------------------------------------
    # TRACK OWN PUBLIC PROPOSALS
    # --------------------------------------------

    previous_targets = []

    for message in sent_messages:

        if message.get("recipients"):
            continue

        signals = extract_evidence(
            message.get("content", ""),
            parsed["all_seats"],
        )

        for signal in signals:

            if signal["kind"] in {
                "commitment", "proposal"
            }:

                previous_targets.append(
                    signal["target"]
                )

            elif signal["kind"] == "retraction":

                previous_targets = [
                    target for target in previous_targets
                    if target != signal["target"]
                ]

    previous = (
        previous_targets[-1]
        if previous_targets else None
    )

    if previous is not None:

        if campaign is not None and previous != campaign:

            add(
                "revise_previous_proposal",
                92,
                "Explain why the new evidence changes "
                "your previous proposal. Do not preserve "
                "an incorrect target merely for consistency.",
                [previous, campaign],
            )

        elif campaign is None and not urgent:

            add(
                "reassess_previous_proposal",
                85,
                "Reassess whether your previous proposal "
                "is supported. Retract unsupported "
                "certainty rather than repeating it.",
                [previous],
            )

    # --------------------------------------------
    # COMMUNICATION EFFICIENCY
    # --------------------------------------------

    undecided = sorted(
        living - {own} - set(intentions)
    )

    if campaign is not None and undecided:

        add(
            "seek_specific_support",
            70,
            "Ask undecided players whether they support "
            "the evidence-based target and why. "
            "Respond to objections rather than issuing "
            "repeated generic calls for consensus.",
            undecided[:5],
        )

    if opportunity == 5:

        add(
            "final_useful_message",
            90 if urgent else 65,
            "This is the final communication opportunity. "
            "Communicate useful new evidence, a justified "
            "vote commitment, or an important correction. "
            "Do not invent suspicion to fill the quota.",
        )

    objectives.sort(
        key=lambda item: item["priority"],
        reverse=True,
    )

    return {
        "available": True,
        "stage": stage,
        "opportunity": opportunity,
        "remaining_after_this": 5 - opportunity,
        "urgent": urgent,
        "campaign_target": campaign,
        "campaign_evidence_quality": quality,
        "best_immediate_vote": decision["best_immediate_vote"],
        "latest_public_proposal": previous,
        "threatened_seer_claimants": threatened_claimants,
        "invalid_claimants": sorted(invalid_claimants),
        "objectives": objectives[:6],
        "instruction": (
            "Use these objectives instead of automatic "
            "coalition building. Voting popularity is "
            "not evidence of guilt. Preserve uncertainty, "
            "respect legal messaging limits, and make "
            "your own strategic decisions."
        ),
    }
