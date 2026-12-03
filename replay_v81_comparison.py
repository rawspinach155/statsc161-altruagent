"""Offline Pokemon tactical search comparison.

Each observation is evaluated independently using
only its saved current-match, current-seat memory.

No LLM or network requests are required.
"""

import argparse
import csv
import json
import sys

from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import mean
from time import perf_counter


parser = argparse.ArgumentParser()

parser.add_argument(
    "--repo",
    required=True,
)

parser.add_argument(
    "--observations",
    required=True,
)

parser.add_argument(
    "--output",
    required=True,
)

parser.add_argument(
    "--version",
    required=True,
)

parser.add_argument(
    "--limit",
    type=int,
    default=None,
)

args = parser.parse_args()

repo = Path(args.repo).resolve()

sys.path.insert(0, str(repo))

from examples.llm.pokemon_stats import (
    DraftCardMemory,
)

from examples.llm.pokemon_uncertain_stats import (
    find_missing_opponents,
)

from examples.llm.pokemon_tactical_search import (
    search_tactical_actions,
)

from examples.llm.pokemon_uncertain_search import (
    search_uncertain_actions,
)

import examples.llm.pokemon_tactical_search as tactical_module
import examples.llm.pokemon_uncertain_search as uncertain_module


# Ensure imports come from the requested repository.
for module in (tactical_module, uncertain_module):

    assert Path(
        module.__file__
    ).resolve().is_relative_to(repo), (
        module.__file__
    )


root = Path(args.observations).resolve()

paths = sorted(
    root.rglob("*moving*.json")
)

assert paths, "No observations found."

output = Path(args.output).resolve()

output.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fields = [

    "version",
    "file",
    "session_seat",
    "turn",
    "mode",
    "missing_species",
    "available",
    "reason",
    "elapsed_seconds",
    "ranking_stage",
    "broad_complete",
    "refinement_complete",
    "simulations",
    "responses",
    "behavior_weighting_active",
    "best_category",
    "best_actions",
    "best_score",
    "worst_score",
    "expected_ally_knockouts",
    "expected_opponent_knockouts",
    "memory_integrity",
    "error",
]

counts = Counter()
times = []

started = perf_counter()

print("Version:", args.version)
print("Repository:", repo)
print("Observations:", root)
print("Tactical module:", tactical_module.__file__)
print("Uncertain module:", uncertain_module.__file__)
print("Files discovered:", len(paths))


with output.open(
    "w",
    newline="",
) as handle:

    writer = csv.DictWriter(
        handle,
        fieldnames=fields,
    )

    writer.writeheader()

    for path in paths:

        data = json.loads(
            path.read_text()
        )

        raw = data["raw_state"]

        observation = raw["observation"]

        if any(
            observation.get("force_switch") or []
        ):

            counts["forced_switch_skipped"] += 1

            continue

        if (
            args.limit is not None
            and counts["evaluated"] >= args.limit
        ):

            break

        counts["evaluated"] += 1

        row = {

            "version": args.version,

            "file": str(
                path.relative_to(root)
            ),

            "session_seat": str(
                path.parent.relative_to(root)
            ),

            "turn": observation.get("turn"),

            "available": False,

            "memory_integrity": False,
        }

        memory = DraftCardMemory()

        memory.cards = deepcopy(
            data["draft_cards"]
        )

        memory.ambiguous_species = set(
            data.get("ambiguous_species", [])
        )

        original_cards = deepcopy(
            memory.cards
        )

        original_ambiguous = set(
            memory.ambiguous_species
        )

        search_started = perf_counter()

        try:

            missing = find_missing_opponents(
                observation,
                memory,
            )

            row["missing_species"] = json.dumps([

                pokemon["species"]

                for pokemon in missing
            ])

            mode = (
                "uncertain"
                if missing
                else "standard"
            )

            row["mode"] = mode

            counts[mode] += 1

            search = (
                search_uncertain_actions
                if missing
                else search_tactical_actions
            )

            result = search(

                raw,

                memory,

                time_budget=3.0,

                seed=1000,
            )

            available = bool(
                result.get("available")
            )

            row["available"] = available

            row["reason"] = result.get("reason")

            row["ranking_stage"] = result.get(
                "ranking_stage"
            )

            row["broad_complete"] = result.get(
                "broad_search_complete"
            )

            row["refinement_complete"] = result.get(
                "refinement_complete"
            )

            row["simulations"] = result.get(
                "total_simulations", 0
            )

            row["responses"] = result.get(
                "selected_response_count",

                result.get(
                    "opponent_responses_supported", 0
                ),
            )

            if available:

                counts["available"] += 1

                counts[f"{mode}_available"] += 1

                best = result["rankings"][0]

                row["best_category"] = best.get(
                    "category"
                )

                row["best_actions"] = json.dumps(
                    best["actions"],
                    sort_keys=True,
                )

                row["best_score"] = best.get(
                    "robust_score",

                    best.get("risk_adjusted_score"),
                )

                row["worst_score"] = best.get(
                    "worst_scenario_score",

                    best.get("worst_response_score"),
                )

                row["expected_ally_knockouts"] = (
                    best.get("expected_ally_knockouts")
                )

                row["expected_opponent_knockouts"] = (
                    best.get("expected_opponent_knockouts")
                )

                active = best.get(
                    "behavior_weighting", {}
                ).get("active", False)

                if mode == "uncertain":

                    active = any(

                        entry.get(
                            "behavior_weighting", {}
                        ).get("active", False)

                        for entry in best.get(
                            "scenario_results", []
                        )
                    )

                row["behavior_weighting_active"] = (
                    active
                )

                if active:

                    counts["behavior_weighting_active"] += 1

                if result.get("broad_search_complete"):

                    counts["broad_complete"] += 1

                if result.get("refinement_complete"):

                    counts["refinement_complete"] += 1

            else:

                counts["unavailable"] += 1

                counts[f"{mode}_unavailable"] += 1

                counts[
                    "reason:" + str(
                        result.get("reason")
                    )
                ] += 1

        except Exception as error:

            row["available"] = False

            row["error"] = repr(error)

            counts["exceptions"] += 1

        finally:

            elapsed = (
                perf_counter() - search_started
            )

            row["elapsed_seconds"] = round(
                elapsed, 6
            )

            times.append(elapsed)

            if elapsed > 3.0:

                counts["over_3_seconds"] += 1

            if elapsed > 3.1:

                counts["over_3_1_seconds"] += 1

            integrity = (

                memory.cards == original_cards

                and memory.ambiguous_species
                == original_ambiguous
            )

            row["memory_integrity"] = integrity

            if not integrity:

                counts["memory_integrity_failures"] += 1

            writer.writerow(row)

            handle.flush()

        print(

            f"[{counts['evaluated']:03d}] "

            f"{row.get('mode')} "

            f"Turn={row['turn']} "

            f"Available={row['available']} "

            f"Adaptive="
            f"{row.get('behavior_weighting_active', False)} "

            f"Stage={row.get('ranking_stage')} "

            f"Time={elapsed:.3f}s",

            flush=True,
        )


print("\n=== REPLAY SUMMARY ===")

for key, value in counts.items():

    print(f"{key}: {value}")

if times:

    ordered = sorted(times)

    p95 = ordered[
        int(0.95 * (len(ordered) - 1))
    ]

    print("Mean search seconds:", round(mean(times), 4))

    print("P95 search seconds:", round(p95, 4))

    print("Maximum search seconds:", round(max(times), 4))

print(
    "Total runtime seconds:",
    round(perf_counter() - started, 2),
)

print("Output CSV:", output)

print("API requests: 0")
