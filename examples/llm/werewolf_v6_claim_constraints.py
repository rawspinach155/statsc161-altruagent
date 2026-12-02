"""Mechanical consistency checks for public seer claims.

Claims remain unverified dialogue, not confirmed facts.
Only information visible to the current seat is used.
"""

from __future__ import annotations

from collections import defaultdict

from examples.llm.werewolf_inference import (
    resolve_wolf_count,
)

from examples.llm.werewolf_v6_evidence import (
    extract_evidence,
)


def assess_claim_constraints(parsed, memory):

    wolves = resolve_wolf_count(parsed)

    if wolves is None:
        return {}

    seats = set(parsed["all_seats"])

    current_day = parsed.get("day")

    histories = defaultdict(list)

    for message in memory.get_public_messages():

        sender = message["sender"]

        if sender not in seats:
            continue

        signals = extract_evidence(
            message["content"],
            seats,
        )

        for signal in signals:

            if signal["kind"] != "investigation_claim":
                continue

            target = signal["target"]

            if target == sender:
                continue

            histories[sender].append({
                "target": target,
                "role": signal["claimed_role"],
                "day": message.get(
                    "day_first_observed"
                ),
                "message_id": message["message_id"],
            })

    assessments = {}

    for sender, history in histories.items():

        violations = []

        target_roles = defaultdict(set)

        first_observed = {}

        for report in history:

            target = report["target"]
            role = report["role"]
            day = report["day"]

            target_roles[target].add(role)

            if (
                isinstance(day, int)
                and not isinstance(day, bool)
                and isinstance(current_day, int)
                and 1 <= day <= current_day
            ):

                first_observed[target] = min(
                    day,
                    first_observed.get(target, day),
                )

        # At most one investigation per night.
        # Night 1 allows a seer investigation.
        # Check every observed historical day.

        for day in sorted(
            set(first_observed.values())
        ):

            reported_by_day = sorted(
                target

                for target, first_day
                in first_observed.items()

                if first_day <= day
            )

            if len(reported_by_day) > day:

                violations.append({
                    "kind": "investigation_capacity_exceeded",
                    "day": day,
                    "claimed_targets": reported_by_day,
                    "claimed_count": len(
                        reported_by_day
                    ),
                    "maximum_possible": day,
                })

                break

        claimed_wolves = sorted(
            target

            for target, roles
            in target_roles.items()

            if "wolf" in roles
        )

        if len(claimed_wolves) > wolves:

            violations.append({
                "kind": "too_many_claimed_wolves",
                "targets": claimed_wolves,
                "maximum_possible": wolves,
            })

        claimed_nonwolves = sorted(
            target

            for target, roles
            in target_roles.items()

            if "nonwolf" in roles
        )

        # A genuine seer cannot investigate themselves
        # as an additional distinct nonwolf.

        max_nonwolves = len(seats) - wolves - 1

        if len(claimed_nonwolves) > max_nonwolves:

            violations.append({
                "kind": "too_many_claimed_nonwolves",
                "targets": claimed_nonwolves,
                "maximum_possible": max_nonwolves,
            })

        for target, roles in target_roles.items():

            if len(roles) > 1:

                violations.append({
                    "kind": "conflicting_results",
                    "target": target,
                    "roles": sorted(roles),
                })

        assessments[sender] = {
            "mechanically_consistent": not violations,

            "distinct_investigation_targets": len(
                target_roles
            ),

            "claimed_wolves": claimed_wolves,

            "claimed_nonwolves": claimed_nonwolves,

            "first_observed_days": first_observed,

            "violations": violations,

            "note": (
                "Assessment concerns reported claims, "
                "not verified player alignment."
            ),
        }

    return assessments
