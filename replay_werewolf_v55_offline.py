"""Offline historical evaluation of V5.5 voting improvements."""

import json
import re

from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
from statistics import mean

from examples.llm.werewolf_inference import (
    parse_game_state,
)

from examples.llm.werewolf_memory import (
    WerewolfMemory,
)

from examples.llm.werewolf_joint_inference import (
    analyze_joint_inference,
)

from examples.llm.werewolf_prompt_compact import (
    compact_joint_inference,
)

from examples.llm.werewolf_evidence_v55 import (
    extract_evidence,
)

from examples.llm.werewolf_decision_quality import (
    assess_vote,
)


ROOT = Path("werewolf_v54_observations")

OUTPUT = Path("werewolf_v55_replay_results")

OUTPUT.mkdir(exist_ok=True)

assert ROOT.exists(), "Historical observations missing"


def vote_target(action):

    label = str(action.get("label") or "").strip()

    if label.casefold() == "abstain":
        return None

    match = re.fullmatch(
        r"Vote to eliminate Player\s*(\d+)",
        label,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Unrecognized vote label: {label}"
        )

    return int(match.group(1))


groups = defaultdict(list)

for path in ROOT.rglob("*.json"):

    if path.name.endswith(".decision.json"):
        continue

    data = json.loads(path.read_text())

    key = (
        data["session_id"],
        data["seat"],
    )

    groups[key].append((path, data))


results = []

counts = Counter()

trigger_counts = Counter()

times = []

for (session, seat), observations in sorted(
    groups.items()
):

    # Maintain separate memory for each seat
    # in each individual game.

    memory = WerewolfMemory()

    memory.reset(session)

    observations.sort(
        key=lambda item: (
            item[1].get("recorded_at", 0),
            item[1].get("decision_number", 0),
        )
    )

    for path, data in observations:

        raw = data["raw_state"]

        memory.ingest(raw)

        if data.get("decision_type") != "action":
            continue

        parsed = parse_game_state(raw)

        role = parsed["own_role"]

        phase = parsed["phase"]

        if role not in {"villager", "seer"}:
            continue

        if phase != "day_vote":
            continue

        counts["historical_village_votes"] += 1

        result_path = path.with_suffix(
            ".decision.json"
        )

        if not result_path.exists():

            counts["missing_decisions"] += 1

            continue

        decision = json.loads(
            result_path.read_text()
        )

        action = decision["action"]

        try:

            selected = vote_target(action)

            legal_targets = {
                vote_target(item)
                for item in data["legal_actions"]
            }

            assert selected in legal_targets

        except Exception as exc:

            counts["action_mapping_errors"] += 1

            print("ACTION ERROR:", path, exc)

            continue

        started = perf_counter()

        old = analyze_joint_inference(
            parsed,
            memory,
        )

        new = analyze_joint_inference(
            parsed,
            memory,
            evidence_extractor=extract_evidence,
        )

        if not old.get("available"):

            counts["original_unavailable"] += 1

        if not new.get("available"):

            counts["expanded_unavailable"] += 1

            print("INFERENCE ERROR:", path, new)

            continue

        compact = compact_joint_inference(new)

        review = assess_vote(
            parsed,
            compact,
            selected,
            legal_targets,
        )

        elapsed = perf_counter() - started

        times.append(elapsed)

        counts["successful_replays"] += 1

        if old.get("claims") != new.get("claims"):

            counts["changed_claim_profiles"] += 1

        if review["reconsider"]:

            counts["reconsideration_triggers"] += 1

            for concern in review["concerns"]:

                trigger_counts[concern["kind"]] += 1

        else:

            counts["no_reconsideration"] += 1

        probabilities = new[
            "private_probabilities"
        ]

        old_probabilities = old.get(
            "private_probabilities", {}
        )

        ranked = sorted(
            [
                {
                    "seat": target,

                    "wolf_probability": (
                        probabilities[target]["wolf"]
                    ),

                    "seer_probability": (
                        probabilities[target]["seer"]
                    ),

                    "old_wolf_probability": (
                        old_probabilities.get(
                            target, {}
                        ).get("wolf")
                    ),
                }

                for target in legal_targets

                if target is not None
                and target in probabilities
            ],

            key=lambda item: (
                -item["wolf_probability"],
                item["seat"],
            ),
        )

        record = {
            "path": str(path),

            "session": session,

            "seat": seat,

            "role": role,

            "day": parsed["day"],

            "players": len(parsed["all_seats"]),

            "selected_target": selected,

            "selected_label": action["label"],

            "original_claims": old.get("claims", {}),

            "expanded_claims": new.get("claims", {}),

            "review": review,

            "ranked_suspicions": ranked,

            "elapsed_seconds": elapsed,
        }

        results.append(record)

        print(
            f"PASS | Session={session[:8]} "
            f"| Seat={seat:2} "
            f"| Role={role:8} "
            f"| Day={parsed['day']} "
            f"| Vote={str(selected):4} "
            f"| Review={review['reconsider']} "
            f"| Time={elapsed:.4f}s"
        )


print("\n=== REPLAY SUMMARY ===")

for key, value in counts.items():
    print(f"{key}: {value}")

print("\n=== RECONSIDERATION TRIGGERS ===")

for key, value in trigger_counts.items():
    print(f"{key}: {value}")

if times:

    print("\nMean replay time:", round(mean(times), 4))

    print("Max replay time:", round(max(times), 4))


print("\n=== TARGETED FIRST-GAME VOTE ===")

for result in results:

    if (
        result["session"]
        == "23b77c63-c520-4921-802f-2ce4ae9af72d"
        and result["seat"] == 3
        and result["day"] == 1
    ):

        print(json.dumps(result, indent=2))


output = OUTPUT / "offline_replay.json"

output.write_text(
    json.dumps(
        {
            "summary": dict(counts),
            "trigger_counts": dict(trigger_counts),
            "results": results,
        },
        indent=2,
        default=str,
    )
)

print("\nSaved:", output)

print("API requests: 0")
