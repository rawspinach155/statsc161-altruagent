
"""Automated benchmark runner for Pokemon agents.

Automatically manages:
- Agent combinations
- Alternating seat assignments
- Match result extraction
- CSV result storage
- Individual match logs
- Win-rate summaries
- Resume interrupted experiments
- Corrected reliability metrics
- Historical log reanalysis
- Fallback-free performance summaries

Match creation remains manual through AltruAgent.
"""

from __future__ import annotations

import csv
import os
import re
import sys
import time
import signal
import subprocess

from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

AGENTS = [
    "v8",
    "v9",
]

SMOKE_TEST = "--smoke" in sys.argv

MATCHES_PER_PAIR = 1 if SMOKE_TEST else 10

FULL_ROUND_ROBIN = False

EXPERIMENTS = [
    ("v9", "v8"),
]

if FULL_ROUND_ROBIN:

    EXPERIMENTS = list(
        combinations(AGENTS, 2)
    )


OUTPUT_DIR = Path(
    "v9_benchmark_results/smoke"
    if SMOKE_TEST
    else "v9_benchmark_results/formal"
)
LOG_DIR = OUTPUT_DIR / "logs"
RESULTS_FILE = OUTPUT_DIR / "results.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)


# Preserve the existing CSV format.
CSV_FIELDS = [
    "match_id",
    "experiment",
    "trial",
    "timestamp",
    "seat_0",
    "seat_1",
    "winner",
    "loser",
    "seat_0_score",
    "seat_1_score",
    "termination_reason",
    "runtime_seconds",
    "rate_limit_errors",
    "invalid_responses",
    "fallback_mentions",
    "analysis_errors",
    "llm_decisions",
    "log_file",
]


# ============================================================
# MATCH RESULT PARSING
# ============================================================

RESULT_PATTERN = re.compile(
    r"finished: your agent "
    r"\(player (\d+)\) "
    r"(won|lost|drew) "
    r"\(termination_reason=([^,]+), "
    r"score=([-\d.]+)\)"
)

HTTP_ERROR_PATTERN = re.compile(
    r"HTTP\s+(\d{3})",
    re.IGNORECASE,
)

TOKEN_USAGE_PATTERN = re.compile(
    r"\btotal_tokens=(\d+)\b"
)


# ============================================================
# RELIABILITY METRICS
# ============================================================

def empty_metrics():

    return {
        "rate_limit_errors": 0,
        "http_503_errors": 0,
        "other_provider_errors": 0,
        "deadline_errors": 0,
        "invalid_responses": 0,
        "fallback_mentions": 0,
        "analysis_errors": 0,
        "llm_decisions": 0,
        "total_tokens": 0,
        "token_usage_records": 0,
    }


def update_metrics(metrics, line):
    """Classify one log line without double counting."""

    lower = line.lower()

    # Only count HTTP failures from the LLM error line.
    # Do not count UUIDs or duplicate provider diagnostics.
    if "invalid model response" in lower:

        http_match = HTTP_ERROR_PATTERN.search(
            line
        )

        if http_match:

            status = int(http_match.group(1))

            if status == 429:

                metrics["rate_limit_errors"] += 1

            elif status == 503:

                metrics["http_503_errors"] += 1

            else:

                metrics["other_provider_errors"] += 1

        elif "deadline" in lower:

            metrics["deadline_errors"] += 1

        elif (
            "request failed" in lower
            or "response had no message" in lower
        ):

            metrics["other_provider_errors"] += 1

        else:

            metrics["invalid_responses"] += 1

    # Track fallback mentions separately.
    if "fallback" in lower:

        metrics["fallback_mentions"] += 1

    # Track tactical and memory analysis failures.
    if (
        "analysis unavailable" in lower
        or "could not reconstruct" in lower
    ):

        metrics["analysis_errors"] += 1

    # Count logged LLM decisions.
    if (
        "[llm] choose_action:" in line
        or "[llm] select_lineup:" in line
        or "[llm] doubles_turn:" in line
    ) and (
        "invalid model response" not in lower
        and "fallback" not in lower
    ):

        metrics["llm_decisions"] += 1

    # Read actual token usage from the upgraded provider.
    if "[usage]" in lower:

        usage = TOKEN_USAGE_PATTERN.search(
            line
        )

        if usage:

            metrics["total_tokens"] += int(
                usage.group(1)
            )

            metrics["token_usage_records"] += 1


def analyze_log(log_file):
    """Recalculate reliability metrics from a saved log."""

    path = Path(log_file)

    if not path.is_file():
        return None

    metrics = empty_metrics()

    match_started = False

    try:

        with path.open(
            encoding="utf-8",
            errors="replace",
        ) as f:

            for line in f:

                if "Match assigned:" in line:
                    match_started = True

                if not match_started:
                    continue

                update_metrics(
                    metrics,
                    line,
                )

                if "Match finished." in line:
                    break

    except OSError:

        return None

    if not match_started:
        return None

    return metrics


def get_result_metrics(result):
    """Prefer corrected metrics from the original match log."""

    metrics = analyze_log(
        result.get("log_file", "")
    )

    if metrics is not None:
        return metrics

    # Fall back to historical CSV values if a log is missing.
    # These values may contain the older counting errors.
    metrics = empty_metrics()

    for key in (
        "rate_limit_errors",
        "invalid_responses",
        "fallback_mentions",
        "analysis_errors",
        "llm_decisions",
    ):

        try:

            metrics[key] = int(
                result.get(key, 0) or 0
            )

        except (ValueError, TypeError):

            metrics[key] = 0

    return metrics


# ============================================================
# CSV STORAGE
# ============================================================

def load_results():

    if not RESULTS_FILE.exists():
        return []

    with RESULTS_FILE.open(
        newline="",
        encoding="utf-8",
    ) as f:

        return list(
            csv.DictReader(f)
        )


def save_result(result):

    write_header = (
        not RESULTS_FILE.exists()
        or RESULTS_FILE.stat().st_size == 0
    )

    # Only write existing CSV columns.
    # Additional metrics are reconstructed from logs.
    csv_result = {
        field: result.get(field, "")
        for field in CSV_FIELDS
    }

    with RESULTS_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=CSV_FIELDS,
        )

        if write_header:
            writer.writeheader()

        writer.writerow(csv_result)


# ============================================================
# SINGLE MATCH EXECUTION
# ============================================================

def run_match(
    agent_a,
    agent_b,
    trial,
):

    experiment = f"{agent_a}_vs_{agent_b}"

    # Alternate seats between trials.
    if trial % 2 == 1:

        seat_0 = agent_a
        seat_1 = agent_b

    else:

        seat_0 = agent_b
        seat_1 = agent_a

    match_id = f"{experiment}_{trial:03d}"

    timestamp = datetime.now().isoformat(
        timespec="seconds"
    )

    log_file = (
        LOG_DIR
        / f"{match_id}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    )

    env = os.environ.copy()

    env["BENCHMARK_SEAT_0"] = seat_0
    env["BENCHMARK_SEAT_1"] = seat_1
    env["PYTHONUNBUFFERED"] = "1"
    env["POKEMON_CARD_RECOVERY"] = "0"

    command = [
        sys.executable,
        "-u",
        "-m",
        "agent",
        "--match",
        "--agent",
        "examples.frozen_v9_benchmark_agent",
    ]

    print("\n" + "=" * 70)

    print("EXPERIMENT:", experiment)
    print("TRIAL:", trial)
    print("SEAT 0:", seat_0)
    print("SEAT 1:", seat_1)

    print("=" * 70)

    print(
        "\nCreate ONE Pokemon self-play match "
        "on the AltruAgent dashboard."
    )

    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    player_results = {}

    worker_initializations = {}

    worker_fingerprints = {}

    expected_versions = {
        0: seat_0,
        1: seat_1,
    }

    expected_sources = {
        "v8": {
            "commit": "8bca93e",
            "damage_hash": "ed9efab96fec3a66",
            "moves_hash": "6dbe2278c5921082",
        },

        "v9": {
            "commit": "dcec878",
            "damage_hash": "ed9efab96fec3a66",
            "moves_hash": "6dbe2278c5921082",
        },
    }


    match_started = False
    match_finished = False
    started_at = None
    finished_at = None

    metrics = empty_metrics()

    try:

        with log_file.open(
            "w",
            encoding="utf-8",
        ) as log:

            for line in process.stdout:

                line = line.rstrip("\n")

                print(line, flush=True)

                log.write(line + "\n")
                log.flush()

                if "Match assigned:" in line:

                    if match_started:

                        raise RuntimeError(
                            "Multiple matches detected. "
                            "Create only one match at a time."
                        )

                    if (
                        "pokemon_vgc_doubles_draft"
                        not in line
                    ):

                        raise RuntimeError(
                            "Expected a Pokemon match."
                        )

                    if "self-play" not in line.lower():

                        raise RuntimeError(
                            "Expected a self-play match "
                            "with both seats self-hosted."
                        )

                    match_started = True

                    started_at = time.monotonic()

                if not match_started:
                    continue

                initialization = re.search(
                    '\\[benchmark\\] Seat (\\d): (V[89]) AGENT pid=(\\d+) commit=([a-f0-9]+)',
                    line,
                )

                if initialization:

                    seat = int(initialization.group(1))
                    version = initialization.group(2).lower()
                    pid = int(initialization.group(3))
                    commit = initialization.group(4)

                    if expected_versions.get(seat) != version:

                        raise RuntimeError(
                            "Incorrect benchmark seat assignment"
                        )

                    if commit != expected_sources[version]["commit"]:

                        raise RuntimeError(
                            "Incorrect frozen commit"
                        )

                    if seat in worker_initializations:

                        raise RuntimeError(
                            "Duplicate worker initialization"
                        )

                    worker_initializations[seat] = {
                        "version": version,
                        "pid": pid,
                        "commit": commit,
                    }

                fingerprint_match = re.search(
                    '\\[benchmark\\] Seat (\\d): damage_hash=([a-f0-9]+) moves_hash=([a-f0-9]+)',
                    line,
                )

                if fingerprint_match:

                    seat = int(fingerprint_match.group(1))
                    version = expected_versions[seat]

                    actual_damage = fingerprint_match.group(2)
                    actual_moves = fingerprint_match.group(3)

                    expected = expected_sources[version]

                    if actual_damage != expected["damage_hash"]:

                        raise RuntimeError(
                            "Incorrect damage estimator fingerprint"
                        )

                    if actual_moves != expected["moves_hash"]:

                        raise RuntimeError(
                            "Incorrect move database fingerprint"
                        )

                    worker_fingerprints[seat] = True

                # Corrected reliability measurements.
                update_metrics(
                    metrics,
                    line,
                )

                # Extract each player's final result.
                match = RESULT_PATTERN.search(
                    line
                )

                if match:

                    player = int(
                        match.group(1)
                    )

                    if player not in (1, 2):

                        raise RuntimeError(
                            f"Unexpected player: {player}"
                        )

                    player_results[player - 1] = {
                        "outcome": match.group(2),

                        "termination_reason": (
                            match.group(3)
                        ),

                        "score": float(
                            match.group(4)
                        ),
                    }

                # Stop after this match finishes.
                if "Match finished." in line:

                    match_finished = True
                    finished_at = time.monotonic()

                    break

    finally:

        # Stop the listener and its child processes.
        if process.poll() is None:

            try:

                os.killpg(
                    process.pid,
                    signal.SIGTERM,
                )

                process.wait(timeout=10)

            except subprocess.TimeoutExpired:

                os.killpg(
                    process.pid,
                    signal.SIGKILL,
                )

                process.wait()

            except ProcessLookupError:

                process.wait()

        if process.stdout:
            process.stdout.close()

    if (
        not match_finished
        or set(player_results) != {0, 1}
        or started_at is None
        or finished_at is None
    ):

        print(
            "\nIncomplete match. "
            "Result not counted."
        )

        print("Log saved to:", log_file)

        return None

    if (
        set(worker_initializations) != {0, 1}
        or set(worker_fingerprints) != {0, 1}
    ):

        print(
            "Source verification incomplete. "
            "Match not counted."
        )

        return None

    if len({
        worker["pid"]
        for worker in worker_initializations.values()
    }) != 2:

        print(
            "Workers were not process-isolated. "
            "Match not counted."
        )

        return None

    print("PASS: Both frozen workers verified")

    runtime = round(
        finished_at - started_at,
        2,
    )

    first = player_results[0]
    second = player_results[1]

    winner = ""
    loser = ""

    if (
        first["outcome"] == "won"
        and second["outcome"] == "lost"
    ):

        winner = seat_0
        loser = seat_1

    elif (
        second["outcome"] == "won"
        and first["outcome"] == "lost"
    ):

        winner = seat_1
        loser = seat_0

    elif (
        first["outcome"] == "drew"
        and second["outcome"] == "drew"
    ):

        winner = "draw"

    else:

        print(
            "Unexpected result combination. "
            "Match not counted."
        )

        return None

    result = {
        "match_id": match_id,

        "experiment": experiment,

        "trial": trial,

        "timestamp": timestamp,

        "seat_0": seat_0,

        "seat_1": seat_1,

        "winner": winner,

        "loser": loser,

        "seat_0_score": first["score"],

        "seat_1_score": second["score"],

        "termination_reason": (
            first["termination_reason"]
            if first["termination_reason"]
            == second["termination_reason"]
            else (
                first["termination_reason"]
                + "/"
                + second["termination_reason"]
            )
        ),

        "runtime_seconds": runtime,

        **metrics,

        "log_file": str(log_file),
    }

    save_result(result)

    print("\n" + "-" * 70)

    print("MATCH RESULT")
    print("Winner:", winner)
    print("Loser:", loser)
    print("Runtime:", runtime, "seconds")

    print("\nRELIABILITY")

    print(
        "HTTP 429 errors:",
        metrics["rate_limit_errors"],
    )

    print(
        "HTTP 503 errors:",
        metrics["http_503_errors"],
    )

    print(
        "Other provider errors:",
        metrics["other_provider_errors"],
    )

    print(
        "Deadline errors:",
        metrics["deadline_errors"],
    )

    print(
        "Validation errors:",
        metrics["invalid_responses"],
    )

    print(
        "Fallback mentions:",
        metrics["fallback_mentions"],
    )

    print(
        "Analysis errors:",
        metrics["analysis_errors"],
    )

    print(
        "Logged LLM decisions:",
        metrics["llm_decisions"],
    )

    if metrics["token_usage_records"]:

        print(
            "Reported total tokens:",
            metrics["total_tokens"],
        )

    print("\nResults saved to:", RESULTS_FILE)

    print("-" * 70)

    return result


# ============================================================
# PERFORMANCE STATISTICS
# ============================================================

def calculate_statistics(results):

    agent_stats = defaultdict(
        lambda: {
            "games": 0,
            "wins": 0,
            "losses": 0,
            "draws": 0,
        }
    )

    pair_stats = defaultdict(
        lambda: defaultdict(int)
    )

    for result in results:

        seat_0 = result["seat_0"]
        seat_1 = result["seat_1"]
        winner = result["winner"]

        agent_stats[seat_0]["games"] += 1
        agent_stats[seat_1]["games"] += 1

        pair = tuple(
            sorted([seat_0, seat_1])
        )

        pair_stats[pair]["games"] += 1

        if winner == "draw":

            agent_stats[seat_0]["draws"] += 1
            agent_stats[seat_1]["draws"] += 1

            pair_stats[pair]["draw"] += 1

        else:

            loser = result["loser"]

            agent_stats[winner]["wins"] += 1
            agent_stats[loser]["losses"] += 1

            pair_stats[pair][winner] += 1

    return agent_stats, pair_stats


def print_agent_table(agent_stats):

    if not agent_stats:

        print("No qualifying matches.")
        return

    print(
        f"{'Agent':<15}"
        f"{'Games':>8}"
        f"{'Wins':>8}"
        f"{'Losses':>8}"
        f"{'Draws':>8}"
        f"{'Win %':>10}"
    )

    ranked = sorted(
        agent_stats.items(),
        key=lambda item: (
            item[1]["wins"]
            / item[1]["games"]
        ),
        reverse=True,
    )

    for agent, stats in ranked:

        rate = (
            100
            * stats["wins"]
            / stats["games"]
        )

        print(
            f"{agent:<15}"
            f"{stats['games']:>8}"
            f"{stats['wins']:>8}"
            f"{stats['losses']:>8}"
            f"{stats['draws']:>8}"
            f"{rate:>9.1f}%"
        )


def print_pair_stats(pair_stats):

    for pair, stats in sorted(
        pair_stats.items()
    ):

        a, b = pair

        print(
            f"{a} vs {b}: "
            f"{stats[a]}-{stats[b]} "
            f"({stats['draw']} draws)"
        )


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

def print_summary():

    results = load_results()

    if not results:

        print("No completed benchmark matches.")
        return

    agent_stats, pair_stats = (
        calculate_statistics(results)
    )

    print("\n" + "=" * 70)
    print("OVERALL BENCHMARK RESULTS")
    print("=" * 70)

    print_agent_table(agent_stats)

    print("\nHEAD-TO-HEAD RESULTS")

    print_pair_stats(pair_stats)

    # Reanalyze historical logs using corrected metrics.
    totals = empty_metrics()

    fallback_free_results = []

    missing_logs = 0

    for result in results:

        log_metrics = analyze_log(
            result.get("log_file", "")
        )

        if log_metrics is None:

            missing_logs += 1

            metrics = get_result_metrics(
                result
            )

        else:

            metrics = log_metrics

        for key in totals:

            totals[key] += metrics.get(
                key, 0
            )

        # Only classify a match as fallback-free
        # if its original log is available.
        if (
            log_metrics is not None
            and metrics["fallback_mentions"] == 0
            and result["termination_reason"]
            == "completed"
        ):

            fallback_free_results.append(
                result
            )

    print("\n" + "=" * 70)
    print("CORRECTED RELIABILITY METRICS")
    print("=" * 70)

    print(
        "Total matches:",
        len(results),
    )

    print(
        "Total logged LLM decisions:",
        totals["llm_decisions"],
    )

    print(
        "HTTP 429 errors:",
        totals["rate_limit_errors"],
    )

    print(
        "HTTP 503 errors:",
        totals["http_503_errors"],
    )

    print(
        "Other provider errors:",
        totals["other_provider_errors"],
    )

    print(
        "Deadline errors:",
        totals["deadline_errors"],
    )

    print(
        "Validation errors:",
        totals["invalid_responses"],
    )

    print(
        "Fallback mentions:",
        totals["fallback_mentions"],
    )

    print(
        "Analysis errors:",
        totals["analysis_errors"],
    )

    if totals["token_usage_records"]:

        print(
            "Reported total tokens:",
            f"{totals['total_tokens']:,}",
        )

        print(
            "Responses with token usage:",
            totals["token_usage_records"],
        )

        print(
            "Average tokens per reported response:",
            round(
                totals["total_tokens"]
                / totals["token_usage_records"],
                1,
            ),
        )

    else:

        print(
            "Token usage: unavailable "
            "in existing logs."
        )

    if missing_logs:

        print(
            f"\nWARNING: {missing_logs} match log(s) "
            "could not be analyzed."
        )

        print(
            "Historical CSV metrics were used "
            "where logs were unavailable."
        )

        print(
            "Reliability totals may therefore "
            "include older counting errors."
        )

    # --------------------------------------------------------
    # Fallback-free performance
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PERFORMANCE WITHOUT LOGGED FALLBACKS")
    print("=" * 70)

    print(
        "Qualifying matches:",
        f"{len(fallback_free_results)}/{len(results)}",
    )

    clean_stats, clean_pairs = (
        calculate_statistics(
            fallback_free_results
        )
    )

    print()

    print_agent_table(clean_stats)

    print("\nHEAD-TO-HEAD WITHOUT LOGGED FALLBACKS")

    print_pair_stats(clean_pairs)

    print(
        "\nNote: Fallback-free results are diagnostic "
        "and may be affected by selection bias."
    )

    # --------------------------------------------------------
    # Per-match reliability breakdown
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PER-MATCH RELIABILITY")
    print("=" * 70)

    print(
        f"{'Match':<36}"
        f"{'429':>5}"
        f"{'503':>5}"
        f"{'Other':>7}"
        f"{'Time':>6}"
        f"{'Valid':>7}"
        f"{'Fall':>6}"
    )

    for result in results:

        metrics = get_result_metrics(
            result
        )

        print(
            f"{result['match_id']:<36}"
            f"{metrics['rate_limit_errors']:>5}"
            f"{metrics['http_503_errors']:>5}"
            f"{metrics['other_provider_errors']:>7}"
            f"{metrics['deadline_errors']:>6}"
            f"{metrics['invalid_responses']:>7}"
            f"{metrics['fallback_mentions']:>6}"
        )

    print(
        "\nTime = deadline errors; "
        "Valid = validation errors; "
        "Fall = fallback mentions."
    )

    print(
        "Error metrics are based on log messages, "
        "not independent API telemetry."
    )


# ============================================================
# EXPERIMENT SCHEDULER
# ============================================================

def main():

    if "--summary" in sys.argv:

        print_summary()
        return

    completed = {
        r["match_id"]
        for r in load_results()
    }

    total = (
        len(EXPERIMENTS)
        * MATCHES_PER_PAIR
    )

    print("Pokemon V9 vs V8 benchmark runner")
    print("Experiments:", len(EXPERIMENTS))
    print("Planned matches:", total)

    try:

        for agent_a, agent_b in EXPERIMENTS:

            for trial in range(
                1,
                MATCHES_PER_PAIR + 1,
            ):

                match_id = (
                    f"{agent_a}_vs_"
                    f"{agent_b}_{trial:03d}"
                )

                if match_id in completed:

                    print(
                        "Skipping completed:",
                        match_id,
                    )

                    continue

                result = run_match(
                    agent_a,
                    agent_b,
                    trial,
                )

                if result is None:

                    print(
                        "Benchmark stopped. "
                        "Inspect the log before resuming."
                    )

                    return

                completed.add(match_id)

                print_summary()

    except KeyboardInterrupt:

        print(
            "\nBenchmark interrupted. "
            "Completed results have been saved."
        )

    finally:

        print_summary()


if __name__ == "__main__":

    main()
