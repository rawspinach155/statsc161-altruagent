
"""Resume-safe Werewolf benchmarking experiment.

Compares four agent implementations against
reference opponents at multiple difficulty levels.

Usage:
    python run_werewolf_benchmarks.py
    python run_werewolf_benchmarks.py --summary

Practice matches must be created manually
through the AltruAgent dashboard.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import signal
import subprocess
import sys
import time

from collections import Counter
from datetime import datetime
from pathlib import Path


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

AGENTS = [
    "baseline",
    "strategic",
    "advanced",
    "optimized",
]

DIFFICULTIES = {
    "Easy": 3,
    "Medium": 5,
    "Strong": 2,
}

PLAYER_COUNT = 7

AGENT_MODULE = (
    "examples.werewolf_benchmark_agent"
)

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = (
    ROOT / "werewolf_benchmark_results"
)

LOG_DIR = RESULTS_DIR / "logs"

CSV_PATH = RESULTS_DIR / "results.csv"

TOURNAMENT_ROLE_WEIGHTS = {
    "wolf": 3 / 14,
    "villager": 10 / 14,
    "seer": 1 / 14,
}


# ============================================================
# CSV SCHEMA
# ============================================================

FIELDS = [
    "experiment_id",
    "timestamp",
    "agent",
    "difficulty",
    "trial",
    "players",
    "match_id",
    "role",
    "seat",
    "result",
    "game_score",
    "tournament_score",
    "termination_reason",
    "duration_seconds",
    "llm_requests",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "public_messages",
    "private_messages",
    "action_count",
    "http_429",
    "http_503",
    "other_http_errors",
    "policy_retries",
    "other_validation_errors",
    "deadline_errors",
    "fallback_mentions",
    "analysis_errors",
    "log_file",
]


# ============================================================
# EXPERIMENT SCHEDULE
# ============================================================

def build_schedule():

    schedule = []

    for difficulty, count in (
        DIFFICULTIES.items()
    ):

        for trial in range(1, count + 1):

            for version in AGENTS:

                experiment_id = (
                    f"{version}_"
                    f"{difficulty.lower()}_"
                    f"{trial:02d}"
                )

                schedule.append({
                    "experiment_id": experiment_id,

                    "agent": version,

                    "difficulty": difficulty,

                    "trial": trial,

                    "players": PLAYER_COUNT,
                })

    return schedule


# ============================================================
# RESULTS STORAGE
# ============================================================

def initialize_storage():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not CSV_PATH.exists():

        with CSV_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDS,
            )

            writer.writeheader()

    else:

        with CSV_PATH.open(
            newline="",
            encoding="utf-8",
        ) as file:

            header = next(
                csv.reader(file),
                [],
            )

        if header != FIELDS:

            raise RuntimeError(
                "Existing CSV schema does not match "
                "the current benchmark script."
            )


def load_results():

    if not CSV_PATH.exists():
        return []

    with CSV_PATH.open(
        newline="",
        encoding="utf-8",
    ) as file:

        return list(
            csv.DictReader(file)
        )


def append_result(result):

    with CSV_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )

        writer.writerow(result)

        file.flush()

        os.fsync(file.fileno())


# ============================================================
# TOURNAMENT SCORING
# ============================================================

def calculate_tournament_score(
    role,
    result,
):

    if role == "wolf":

        if result == "win":
            return 2

        if result == "loss":
            return -1

    if role in {"villager", "seer"}:

        if result == "win":
            return 1

        if result == "loss":
            return 0

    return None


# ============================================================
# LOG PARSING
# ============================================================

def parse_log(text):

    role_match = re.search(
        r"\[werewolf-benchmark\]\s+"
        r"Role=(\w+)\s+"
        r"Seat=(\d+)\s+"
        r"Players=(\d+)",
        text,
    )

    role = (
        role_match.group(1).lower()
        if role_match
        else "unknown"
    )

    seat = (
        int(role_match.group(2))
        if role_match
        else None
    )

    players = (
        int(role_match.group(3))
        if role_match
        else None
    )

    finish_pattern = (
        r"\[match werewolf seat=([^\]]+)\]"
        r"\s+finished:.*?"
        r"\b(won|lost)\b"
        r"\s+\("
        r"termination_reason=([^,]+),"
        r"\s*score=([-\d.]+)"
        r"\)"
    )

    finish_matches = re.findall(
        finish_pattern,
        text,
    )

    if len(finish_matches) != 1:

        return None

    (
        match_id,
        outcome,
        termination_reason,
        game_score,
    ) = finish_matches[0]

    result = (
        "win"
        if outcome == "won"
        else "loss"
    )

    usage_lines = [
        line

        for line in text.splitlines()

        if "[usage]" in line
    ]

    prompt_tokens = 0

    completion_tokens = 0

    total_tokens = 0

    for line in usage_lines:

        for field in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ):

            match = re.search(
                rf"\b{field}=(\d+)",
                line,
            )

            if not match:
                continue

            value = int(match.group(1))

            if field == "prompt_tokens":
                prompt_tokens += value

            elif field == "completion_tokens":
                completion_tokens += value

            else:
                total_tokens += value

    public_messages = len(
        re.findall(
            r"\[werewolf-benchmark\]"
            r"\s+Message=public\b",
            text,
        )
    )

    private_messages = len(
        re.findall(
            r"\[werewolf-benchmark\]"
            r"\s+Message=private\b",
            text,
        )
    )

    action_count = len(
        re.findall(
            r"\[werewolf-benchmark\]"
            r"\s+Decision=\d+",
            text,
        )
    )

    http_429 = 0

    http_503 = 0

    other_http_errors = 0

    policy_retries = 0

    other_validation_errors = 0

    deadline_errors = 0

    fallback_mentions = 0

    analysis_errors = 0

    for line in text.splitlines():

        lower = line.lower()

        invalid_response = (
            "invalid response" in lower
            or "invalid model response" in lower
        )

        if invalid_response:

            http_match = re.search(
                r"\bhttp(?:\s+error)?"
                r"[\s:=]+([45]\d{2})\b",
                lower,
            )

            if http_match:

                code = int(
                    http_match.group(1)
                )

                if code == 429:
                    http_429 += 1

                elif code == 503:
                    http_503 += 1

                else:
                    other_http_errors += 1

            elif (
                "too similar" in lower
                or "discussion is still early"
                in lower
            ):

                policy_retries += 1

            elif (
                "deadline" in lower
                or "timed out" in lower
                or "timeout" in lower
            ):

                deadline_errors += 1

            else:

                other_validation_errors += 1

        elif (
            "time budget exhausted" in lower
            or "out of time for another" in lower
        ):

            deadline_errors += 1

        if "fallback" in lower:

            fallback_mentions += 1

        if "analysis error:" in lower:

            analysis_errors += 1

    tournament_score = (
        calculate_tournament_score(
            role,
            result,
        )
    )

    opponent_lines = re.findall(
        r"^\s*Opponents:\s*(.+)$",
        text,
        re.MULTILINE,
    )

    opponents = []

    if len(opponent_lines) == 1:

        opponents = [
            opponent.strip()

            for opponent in
            opponent_lines[0].split(",")
        ]

    return {
        "match_id": match_id,

        "role": role,

        "seat": seat,

        "players": players,

        "result": result,

        "game_score": float(game_score),

        "tournament_score": tournament_score,

        "termination_reason": (
            termination_reason
        ),

        "llm_requests": len(usage_lines),

        "prompt_tokens": prompt_tokens,

        "completion_tokens": completion_tokens,

        "total_tokens": total_tokens,

        "public_messages": public_messages,

        "private_messages": private_messages,

        "action_count": action_count,

        "http_429": http_429,

        "http_503": http_503,

        "other_http_errors": other_http_errors,

        "policy_retries": policy_retries,

        "other_validation_errors": (
            other_validation_errors
        ),

        "deadline_errors": deadline_errors,

        "fallback_mentions": fallback_mentions,

        "analysis_errors": analysis_errors,

        "_opponents": opponents,
    }


# ============================================================
# VALIDATE EXPERIMENT CONDITIONS
# ============================================================

def validate_match(experiment, metrics):

    errors = []

    expected_players = experiment[
        "players"
    ]

    if metrics["players"] != expected_players:

        errors.append(
            f"Expected {expected_players} players, "
            f"observed {metrics['players']}."
        )

    if metrics["role"] not in {
        "wolf",
        "villager",
        "seer",
    }:

        errors.append(
            "Could not determine assigned role."
        )

    expected_opponent = (
        f"Reference {experiment['difficulty']}"
    ).casefold()

    opponents = metrics["_opponents"]

    if len(opponents) != expected_players - 1:

        errors.append(
            "Unexpected number of opponents."
        )

    if any(
        opponent.casefold() != expected_opponent

        for opponent in opponents
    ):

        errors.append(
            "Opponent difficulty does not match "
            "the scheduled experiment."
        )

    if metrics["termination_reason"] != "completed":

        errors.append(
            "Match did not terminate normally."
        )

    existing_ids = {
        row["match_id"]

        for row in load_results()
    }

    if metrics["match_id"] in existing_ids:

        errors.append(
            "This match has already been recorded."
        )

    return errors


# ============================================================
# PROCESS CLEANUP
# ============================================================

def stop_process(process):

    if process.poll() is not None:
        return

    try:

        os.killpg(
            process.pid,
            signal.SIGINT,
        )

        process.wait(timeout=8)

    except subprocess.TimeoutExpired:

        try:

            os.killpg(
                process.pid,
                signal.SIGTERM,
            )

            process.wait(timeout=5)

        except subprocess.TimeoutExpired:

            os.killpg(
                process.pid,
                signal.SIGKILL,
            )

            process.wait()

    except ProcessLookupError:

        pass


# ============================================================
# RUN ONE BENCHMARK MATCH
# ============================================================

def run_match(experiment):

    version = experiment["agent"]

    difficulty = experiment["difficulty"]

    experiment_id = experiment[
        "experiment_id"
    ]

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    log_path = LOG_DIR / (
        f"{experiment_id}_{timestamp}.log"
    )

    environment = os.environ.copy()

    environment[
        "WEREWOLF_BENCHMARK_AGENT"
    ] = version

    command = [
        sys.executable,
        "-u",
        "-m",
        "agent",
        "--match",
        "--agent",
        AGENT_MODULE,
    ]

    print("\nStarting benchmark runner...")

    print("Log file:", log_path)

    process = subprocess.Popen(
        command,

        cwd=ROOT,

        env=environment,

        stdout=subprocess.PIPE,

        stderr=subprocess.STDOUT,

        text=True,

        bufsize=1,

        start_new_session=True,
    )

    started = None

    finished = None

    lines = []

    try:

        with log_path.open(
            "w",
            encoding="utf-8",
        ) as log_file:

            for line in process.stdout:

                print(
                    line,
                    end="",
                    flush=True,
                )

                log_file.write(line)

                log_file.flush()

                lines.append(line)

                if (
                    "[match werewolf seat="
                    in line
                    and "starting" in line
                ):

                    started = time.monotonic()

                if (
                    "[match werewolf seat="
                    in line
                    and "finished:" in line
                ):

                    finished = (
                        time.monotonic()
                    )

                if line.strip() == "Match finished.":

                    break

    finally:

        stop_process(process)

        if process.stdout:

            process.stdout.close()

    metrics = parse_log(
        "".join(lines)
    )

    if metrics is None:

        print(
            "\nNo complete match result found."
        )

        print(
            "The log has been preserved."
        )

        return None

    errors = validate_match(
        experiment,
        metrics,
    )

    if errors:

        print(
            "\nMatch excluded from benchmark:"
        )

        for error in errors:

            print("-", error)

        print("Log preserved:", log_path)

        return None

    metrics.pop("_opponents", None)

    duration = None

    if (
        started is not None
        and finished is not None
    ):

        duration = round(
            finished - started,
            2,
        )

    result = {
        **experiment,

        **metrics,

        "timestamp": timestamp,

        "duration_seconds": duration,

        "log_file": str(
            log_path.relative_to(ROOT)
        ),
    }

    append_result(result)

    print("\n" + "=" * 60)

    print("MATCH RECORDED")

    print("Agent:", version)

    print("Difficulty:", difficulty)

    print("Role:", result["role"])

    print("Result:", result["result"])

    print(
        "Tournament points:",
        result["tournament_score"],
    )

    print(
        "Total tokens:",
        result["total_tokens"],
    )

    print(
        "Duration:",
        result["duration_seconds"],
        "seconds",
    )

    print("=" * 60)

    return result


# ============================================================
# STATISTICAL SUMMARIES
# ============================================================

def integer_value(row, field):

    try:

        return int(
            float(row.get(field) or 0)
        )

    except (TypeError, ValueError):

        return 0


def role_adjusted_score(rows):

    role_win_rates = {}

    for role in (
        "wolf",
        "villager",
        "seer",
    ):

        subset = [
            row

            for row in rows

            if row["role"] == role
        ]

        if not subset:

            # Do not fabricate estimates for
            # roles that were never observed.
            return None

        wins = sum(
            row["result"] == "win"

            for row in subset
        )

        role_win_rates[role] = (
            wins / len(subset)
        )

    return (
        TOURNAMENT_ROLE_WEIGHTS["wolf"]
        * (3 * role_win_rates["wolf"] - 1)

        + TOURNAMENT_ROLE_WEIGHTS["villager"]
        * role_win_rates["villager"]

        + TOURNAMENT_ROLE_WEIGHTS["seer"]
        * role_win_rates["seer"]
    )


def print_summary():

    rows = load_results()

    schedule = build_schedule()

    print("\n" + "=" * 80)

    print("WEREWOLF BENCHMARK SUMMARY")

    print("=" * 80)

    print(
        f"Completed: {len(rows)}"
        f"/{len(schedule)}"
    )

    if not rows:

        print(
            "No completed benchmark matches."
        )

        return

    print("\nOVERALL PERFORMANCE")

    print(
        f"{'Agent':<14}"
        f"{'Games':>7}"
        f"{'Wins':>7}"
        f"{'Win %':>9}"
        f"{'Points':>9}"
        f"{'Pts/Game':>11}"
        f"{'Adjusted':>12}"
    )

    for version in AGENTS:

        subset = [
            row

            for row in rows

            if row["agent"] == version
        ]

        count = len(subset)

        if not count:
            continue

        wins = sum(
            row["result"] == "win"

            for row in subset
        )

        points = sum(
            integer_value(
                row,
                "tournament_score",
            )

            for row in subset
        )

        adjusted = role_adjusted_score(
            subset
        )

        adjusted_text = (
            f"{adjusted:.3f}"

            if adjusted is not None

            else "N/A"
        )

        print(
            f"{version:<14}"
            f"{count:>7}"
            f"{wins:>7}"
            f"{100 * wins / count:>8.1f}%"
            f"{points:>9}"
            f"{points / count:>11.3f}"
            f"{adjusted_text:>12}"
        )

    print("\nPERFORMANCE BY ROLE")

    for version in AGENTS:

        print(f"\n{version.upper()}")

        for role in (
            "wolf",
            "villager",
            "seer",
        ):

            subset = [
                row

                for row in rows

                if row["agent"] == version

                and row["role"] == role
            ]

            count = len(subset)

            if not count:

                print(
                    f"  {role:<10}: not tested"
                )

                continue

            wins = sum(
                row["result"] == "win"

                for row in subset
            )

            print(
                f"  {role:<10}: "
                f"{wins}/{count} wins "
                f"({100 * wins / count:.1f}%)"
            )

    print("\nPERFORMANCE BY DIFFICULTY")

    for difficulty in DIFFICULTIES:

        print(f"\n{difficulty}")

        for version in AGENTS:

            subset = [
                row

                for row in rows

                if row["agent"] == version

                and row["difficulty"] == difficulty
            ]

            if not subset:
                continue

            wins = sum(
                row["result"] == "win"

                for row in subset
            )

            print(
                f"  {version:<12}: "
                f"{wins}/{len(subset)} wins"
            )

    print("\nRESOURCE CONSUMPTION")

    for version in AGENTS:

        subset = [
            row

            for row in rows

            if row["agent"] == version
        ]

        if not subset:
            continue

        tokens = sum(
            integer_value(
                row,
                "total_tokens",
            )

            for row in subset
        )

        requests = sum(
            integer_value(
                row,
                "llm_requests",
            )

            for row in subset
        )

        public = sum(
            integer_value(
                row,
                "public_messages",
            )

            for row in subset
        )

        private = sum(
            integer_value(
                row,
                "private_messages",
            )

            for row in subset
        )

        print(f"\n{version.upper()}")

        print(
            f"  Total reported tokens: "
            f"{tokens:,}"
        )

        print(
            f"  Average tokens per match: "
            f"{tokens / len(subset):,.0f}"
        )

        if requests:

            print(
                f"  Average tokens per "
                f"reported request: "
                f"{tokens / requests:,.0f}"
            )

        print(
            f"  Average public messages: "
            f"{public / len(subset):.2f}"
        )

        print(
            f"  Average private messages: "
            f"{private / len(subset):.2f}"
        )

    print("\nRELIABILITY METRICS")

    error_fields = [
        "http_429",
        "http_503",
        "other_http_errors",
        "policy_retries",
        "other_validation_errors",
        "deadline_errors",
        "fallback_mentions",
        "analysis_errors",
    ]

    for version in AGENTS:

        subset = [
            row

            for row in rows

            if row["agent"] == version
        ]

        if not subset:
            continue

        print(f"\n{version.upper()}")

        for field in error_fields:

            count = sum(
                integer_value(row, field)

                for row in subset
            )

            print(
                f"  {field}: {count}"
            )

    print("\nASSIGNED ROLE DISTRIBUTION")

    print(
        dict(
            Counter(
                row["role"]
                for row in rows
            )
        )
    )

    print(
        "\nAdjusted scores use the 14-player "
        "tournament role distribution."
    )

    print(
        "N/A indicates at least one "
        "unobserved role."
    )

    print("\nResults saved to:", CSV_PATH)


# ============================================================
# MAIN BENCHMARK LOOP
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary",
        action="store_true",
    )

    args = parser.parse_args()

    initialize_storage()

    if args.summary:

        print_summary()

        return

    schedule = build_schedule()

    completed = {
        row["experiment_id"]

        for row in load_results()
    }

    pending = [
        experiment

        for experiment in schedule

        if experiment["experiment_id"]
        not in completed
    ]

    print("\n" + "=" * 60)

    print("WEREWOLF BENCHMARK EXPERIMENT")

    print("=" * 60)

    print("Total planned:", len(schedule))

    print(
        "Already completed:",
        len(completed),
    )

    print("Remaining:", len(pending))

    for experiment in pending:

        while True:

            print("\n" + "=" * 60)

            print(
                f"Progress: "
                f"{len(completed)}/{len(schedule)}"
            )

            print(
                "Agent:",
                experiment["agent"],
            )

            print(
                "Difficulty:",
                experiment["difficulty"],
            )

            print(
                "Trial:",
                experiment["trial"],
            )

            print(
                "Players:",
                experiment["players"],
            )

            print("=" * 60)

            response = input(
                "\nPress Enter to start the "
                "agent runner, or q to quit: "
            ).strip().lower()

            if response == "q":

                print_summary()

                return

            print(
                "\nOnce the runner says "
                "'Waiting for your next game', "
                "create exactly ONE practice match "
                "with these settings:"
            )

            print("  Game: Werewolf")

            print(
                "  Players:",
                experiment["players"],
            )

            print(
                "  Opponents:",
                f"{experiment['players'] - 1} "
                f"Reference "
                f"{experiment['difficulty']}",
            )

            result = run_match(experiment)

            if result is not None:

                completed.add(
                    experiment[
                        "experiment_id"
                    ]
                )

                break

            print(
                "\nThis experiment remains pending."
            )

    print("\nALL BENCHMARK MATCHES COMPLETED")

    print_summary()


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nBenchmark stopped by user."
        )

        print(
            "Completed results have been saved."
        )
