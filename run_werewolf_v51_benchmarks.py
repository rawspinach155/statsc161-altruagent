"""Extend the original Werewolf benchmark with V5.1.

Preserves all historical experiments and results.
Uses the original runner's scoring and validation.
"""

from collections import Counter
import run_werewolf_benchmarks as benchmark


VERSION = "v51"

# Preserve the original 40-experiment schedule.
original_schedule = benchmark.build_schedule()

assert len(original_schedule) == 40, (
    "Unexpected original benchmark schedule."
)

# Reuse the original difficulty distribution
# and naming convention by copying V3 experiments.
new_experiments = []

for experiment in original_schedule:

    if experiment["agent"] != "advanced":
        continue

    new = dict(experiment)

    new["agent"] = VERSION

    new["experiment_id"] = (
        experiment["experiment_id"].replace(
            "advanced",
            VERSION,
            1,
        )
    )

    new_experiments.append(new)


assert len(new_experiments) == 10

assert Counter(
    row["difficulty"]
    for row in new_experiments
) == {
    "Easy": 3,
    "Medium": 5,
    "Strong": 2,
}

assert all(
    row["players"] == 7
    for row in new_experiments
)

combined_schedule = (
    original_schedule + new_experiments
)

assert len({
    row["experiment_id"]
    for row in combined_schedule
}) == 50


# Register V5.1 for the statistical summaries.
if VERSION not in benchmark.AGENTS:

    if isinstance(benchmark.AGENTS, dict):

        benchmark.AGENTS[VERSION] = (
            "examples.werewolf_v51_agent"
        )

    elif isinstance(benchmark.AGENTS, list):

        benchmark.AGENTS.append(VERSION)

    elif isinstance(benchmark.AGENTS, tuple):

        benchmark.AGENTS += (VERSION,)

    else:

        raise TypeError(
            "Unsupported benchmark AGENTS structure"
        )


# Extend the schedule without modifying
# the original benchmark implementation.
benchmark.build_schedule = (
    lambda: list(combined_schedule)
)


if __name__ == "__main__":

    try:

        benchmark.main()

    except KeyboardInterrupt:

        print("\nBenchmark stopped by user.")
        print("Completed results have been saved.")
