"""Offline integrated voting tests for Werewolf V5.4."""

import json
import math

from time import perf_counter
from statistics import mean

from test_werewolf_v54_scalability import (
    make_parsed,
)

from examples.llm.werewolf_memory import (
    WerewolfMemory,
)

from examples.llm.werewolf_joint_inference import (
    analyze_joint_inference,
)

from examples.llm.werewolf_integrated_voting import (
    simulate_integrated_voting,
)

from examples.llm.werewolf_prompt_compact import (
    compact_joint_inference,
    compact_voting,
)

from examples.werewolf_v5_agent import (
    MAX_VOTE_RANKINGS,
    VOTING_SIMULATIONS,
)


def run_case(players, role):

    parsed = make_parsed(players, role)

    memory = WerewolfMemory()

    start = perf_counter()

    joint = analyze_joint_inference(
        parsed,
        memory,
    )

    inference_time = perf_counter() - start

    assert joint["available"], joint

    start = perf_counter()

    voting = simulate_integrated_voting(
        parsed,
        memory,
        joint_analysis=joint,
        simulations=VOTING_SIMULATIONS,
        seed=42,
    )

    voting_time = perf_counter() - start

    assert voting["available"], voting

    rankings = voting["rankings"]

    expected_targets = (
        set(range(1, players)) | {None}
    )

    actual_targets = {
        row["vote_target"]
        for row in rankings
    }

    assert len(rankings) == players

    assert actual_targets == expected_targets

    assert len(actual_targets) == len(rankings)

    utilities = [
        row["faction_utility"]
        for row in rankings
    ]

    assert all(
        math.isfinite(value)
        for value in utilities
    )

    for row in rankings:

        for name, probability in (
            row["outcome_estimates"].items()
        ):

            assert 0 <= probability <= 1, (
                name,
                probability,
            )

    # Apply the same ranking cap used by V5.

    voting["rankings"] = rankings[
        :MAX_VOTE_RANKINGS
    ]

    assert len(voting["rankings"]) == players

    start = perf_counter()

    compressed_joint = compact_joint_inference(
        joint
    )

    compressed_voting = compact_voting(
        voting
    )

    compression_time = perf_counter() - start

    assert len(
        compressed_joint["role_probabilities"]
    ) == players

    assert len(
        compressed_voting["rankings"]
    ) == players

    assert {
        row[0]
        for row in compressed_voting["rankings"]
    } == expected_targets

    full_chars = len(
        json.dumps(
            {
                "joint": joint,
                "voting": voting,
            },
            default=str,
        )
    )

    compact_chars = len(
        json.dumps(
            {
                "joint": compressed_joint,
                "voting": compressed_voting,
            },
            default=str,
        )
    )

    reduction = (
        1 - compact_chars / full_chars
    ) * 100

    total = (
        inference_time
        + voting_time
        + compression_time
    )

    print(
        f"PASS | Players={players:2} "
        f"| Role={role:8} "
        f"| Alternatives={len(rankings):2} "
        f"| Inference={inference_time:.4f}s "
        f"| Voting={voting_time:.4f}s "
        f"| Compact={compression_time:.4f}s "
        f"| Total={total:.4f}s "
        f"| Reduction={reduction:.1f}%"
    )

    return {
        "players": players,
        "role": role,
        "total": total,
        "reduction": reduction,
    }


def main():

    results = []

    for players in (14, 15, 16):

        for role in (
            "villager",
            "seer",
            "wolf",
        ):

            results.append(
                run_case(players, role)
            )

    print("\n=== VOTING SUMMARY ===")

    for players in (14, 15, 16):

        subset = [
            row["total"]
            for row in results
            if row["players"] == players
        ]

        print(
            f"Players={players} "
            f"| Mean={mean(subset):.4f}s "
            f"| Max={max(subset):.4f}s"
        )

    print(
        "\nMean prompt reduction:",
        round(
            mean(
                row["reduction"]
                for row in results
            ),
            2,
        ),
        "%",
    )

    print("Tests passed:", len(results))
    print("API requests: 0")


if __name__ == "__main__":
    main()
