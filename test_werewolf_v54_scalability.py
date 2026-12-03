"""Offline scalability and correctness tests for Werewolf V5.4."""

from time import perf_counter
from math import comb, isclose
from statistics import mean

from examples.llm.werewolf_inference import (
    DEFAULT_WOLF_COUNTS,
    resolve_wolf_count,
)

from examples.llm.werewolf_joint_inference import (
    analyze_joint_inference,
)

from examples.llm.werewolf_memory import (
    WerewolfMemory,
)


def make_parsed(players, role):

    wolves = DEFAULT_WOLF_COUNTS[players]

    return {
        "session_id": f"synthetic-{players}-{role}",
        "day": 1,
        "phase": "day_vote",
        "own_seat": 0,
        "own_role": role,
        "all_seats": list(range(players)),
        "alive": list(range(players)),
        "dead": {},
        "investigations": {},
        "fellow_wolves": (
            list(range(1, wolves))
            if role == "wolf"
            else []
        ),
        "vote_history": [],
    }


def normalize_probabilities(probabilities):

    normalized = {}

    for seat, values in probabilities.items():

        normalized[int(seat)] = {
            str(role).lower(): float(prob)
            for role, prob in values.items()
        }

    return normalized


def check_probabilities(probabilities, players, wolves):

    probabilities = normalize_probabilities(
        probabilities
    )

    assert len(probabilities) == players

    for seat, values in probabilities.items():

        assert all(
            0 <= p <= 1.000001
            for p in values.values()
        ), (seat, values)

        assert isclose(
            sum(values.values()),
            1.0,
            abs_tol=1e-6,
        ), (seat, values)

    totals = {
        role: sum(
            row.get(role, 0)
            for row in probabilities.values()
        )
        for role in (
            "wolf",
            "seer",
            "villager",
        )
    }

    assert isclose(
        totals["wolf"],
        wolves,
        abs_tol=1e-6,
    ), totals

    assert isclose(
        totals["seer"],
        1,
        abs_tol=1e-6,
    ), totals

    assert isclose(
        totals["villager"],
        players - wolves - 1,
        abs_tol=1e-6,
    ), totals

    return probabilities


def run_case(players, role):

    parsed = make_parsed(players, role)

    wolves = DEFAULT_WOLF_COUNTS[players]

    assert resolve_wolf_count(parsed) == wolves

    memory = WerewolfMemory()

    started = perf_counter()

    result = analyze_joint_inference(
        parsed,
        memory,
    )

    elapsed = perf_counter() - started

    assert result["available"], result

    private = check_probabilities(
        result["private_probabilities"],
        players,
        wolves,
    )

    public = check_probabilities(
        result["public_probabilities"],
        players,
        wolves,
    )

    # Own role is privately confirmed.
    assert isclose(
        private[0][role],
        1.0,
        abs_tol=1e-6,
    )

    # At the beginning of the game, the public
    # model must not reveal our private role.
    assert isclose(
        public[0]["wolf"],
        wolves / players,
        abs_tol=1e-6,
    )

    assert isclose(
        public[0]["seer"],
        1 / players,
        abs_tol=1e-6,
    )

    if role == "wolf":

        for seat in parsed["fellow_wolves"]:

            assert isclose(
                private[seat]["wolf"],
                1.0,
                abs_tol=1e-6,
            )

    expected_public_worlds = (
        comb(players, wolves)
        * (players - wolves)
    )

    assert (
        result["public_world_count"]
        == expected_public_worlds
    )

    print(
        f"PASS | Players={players:2} "
        f"| Role={role:8} "
        f"| PrivateWorlds={result['private_world_count']:6} "
        f"| PublicWorlds={result['public_world_count']:6} "
        f"| Time={elapsed:.4f}s"
    )

    return {
        "players": players,
        "role": role,
        "elapsed": elapsed,
    }


def main():

    results = []

    for players in sorted(DEFAULT_WOLF_COUNTS):

        for role in ("villager", "seer", "wolf"):

            results.append(
                run_case(players, role)
            )

    print("\n=== SCALABILITY SUMMARY ===")

    for players in sorted(DEFAULT_WOLF_COUNTS):

        times = [
            r["elapsed"]
            for r in results
            if r["players"] == players
        ]

        print(
            f"Players={players:2} "
            f"| Mean={mean(times):.4f}s "
            f"| Max={max(times):.4f}s"
        )

    print("\nPassed:", len(results))
    print("API requests: 0")


if __name__ == "__main__":
    main()
