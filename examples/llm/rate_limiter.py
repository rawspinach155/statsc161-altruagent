
"""Shared, deadline-aware Gemini API rate limiter.

Coordinates requests across multiple local agent processes.

Features:
- Configurable request spacing
- Rolling 60-second request budget
- Estimated token budget
- Shared cooldown after rate-limit errors
- Deadline-aware waiting
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
import tempfile

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

REQUEST_INTERVAL = float(
    os.getenv("GEMINI_REQUEST_INTERVAL", "0.5")
)

REQUESTS_PER_MINUTE = int(
    os.getenv("GEMINI_RPM_BUDGET", "120")
)

TOKENS_PER_MINUTE = int(
    os.getenv("GEMINI_TPM_BUDGET", "2000000")
)

MIN_REQUEST_TIME = 3.0

WINDOW_SECONDS = 60.0

RATE_FILE = (
    Path(tempfile.gettempdir())
    / f"altruagent_gemini_{os.getuid()}.lock"
)


# ============================================================
# SHARED STATE
# ============================================================

def read_state(file):

    file.seek(0)

    saved = file.read().strip()

    default = {
        "next_allowed": 0.0,
        "cooldown_until": 0.0,
        "requests": [],
    }

    if not saved:
        return default

    try:

        data = json.loads(saved)

        if isinstance(data, dict):

            return {
                **default,
                **data,
            }

        # Compatibility with the previous limiter,
        # which stored a single timestamp.
        if isinstance(data, (int, float)):

            default["next_allowed"] = float(data)

    except (ValueError, TypeError):
        pass

    return default


def write_state(file, state):

    file.seek(0)

    file.truncate()

    json.dump(state, file)

    file.flush()


def prune_requests(state, now):

    state["requests"] = [
        request
        for request in state["requests"]
        if 0 <= now - request["time"] < WINDOW_SECONDS
    ]


# ============================================================
# TOKEN ESTIMATION
# ============================================================

def estimate_tokens(body):
    """Conservative approximate token count.

    This is not an exact Gemini tokenizer.
    """

    serialized = json.dumps(
        body,
        ensure_ascii=False,
    )

    input_estimate = math.ceil(
        len(serialized.encode("utf-8")) / 3
    )

    output_reserve = 512

    return input_estimate + output_reserve


# ============================================================
# ROLLING BUDGETS
# ============================================================

def calculate_request_wait(state, now):

    requests = state["requests"]

    if len(requests) < REQUESTS_PER_MINUTE:
        return 0.0

    ordered = sorted(
        requests,
        key=lambda r: r["time"],
    )

    index = (
        len(ordered)
        - REQUESTS_PER_MINUTE
    )

    return max(
        0.0,
        ordered[index]["time"]
        + WINDOW_SECONDS
        - now,
    )


def calculate_token_wait(
    state,
    now,
    estimated_tokens,
):

    requests = state["requests"]

    used_tokens = sum(
        request["tokens"]
        for request in requests
    )

    excess = (
        used_tokens
        + estimated_tokens
        - TOKENS_PER_MINUTE
    )

    if excess <= 0:
        return 0.0

    ordered = sorted(
        requests,
        key=lambda r: r["time"],
    )

    released = 0

    for request in ordered:

        released += request["tokens"]

        if released >= excess:

            return max(
                0.0,
                request["time"]
                + WINDOW_SECONDS
                - now,
            )

    return WINDOW_SECONDS


# ============================================================
# REQUEST RESERVATION
# ============================================================

def wait_for_slot(
    timeout=None,
    *,
    estimated_tokens=0,
):
    """Reserve a request slot across local processes.

    Returns the remaining time for the HTTP request.

    Raises TimeoutError if waiting would leave
    insufficient time to make the request.
    """

    start = time.monotonic()

    if (
        REQUEST_INTERVAL < 0
        or REQUESTS_PER_MINUTE <= 0
        or TOKENS_PER_MINUTE <= 0
    ):

        raise ValueError(
            "Invalid Gemini rate-limit configuration"
        )

    if estimated_tokens > TOKENS_PER_MINUTE:

        raise TimeoutError(
            "Estimated request exceeds token budget"
        )

    while True:

        with open(RATE_FILE, "a+") as file:

            fcntl.flock(
                file,
                fcntl.LOCK_EX,
            )

            state = read_state(file)

            now = time.monotonic()

            prune_requests(state, now)

            interval_wait = max(
                0.0,
                state["next_allowed"] - now,
            )

            cooldown_wait = max(
                0.0,
                state["cooldown_until"] - now,
            )

            rpm_wait = calculate_request_wait(
                state,
                now,
            )

            tpm_wait = calculate_token_wait(
                state,
                now,
                estimated_tokens,
            )

            waits = {
                "request interval": interval_wait,
                "shared cooldown": cooldown_wait,
                "RPM budget": rpm_wait,
                "estimated TPM budget": tpm_wait,
            }

            reason = max(
                waits,
                key=waits.get,
            )

            wait = waits[reason]

            remaining = (
                timeout - (now - start)
                if timeout is not None
                else None
            )

            if remaining is not None:

                if wait + MIN_REQUEST_TIME > remaining:

                    raise TimeoutError(
                        f"{reason} wait of {wait:.1f}s "
                        "would exceed decision deadline "
                        f"({remaining:.1f}s remaining)"
                    )

            if wait <= 0:

                state["next_allowed"] = (
                    now + REQUEST_INTERVAL
                )

                state["requests"].append({
                    "time": now,
                    "tokens": estimated_tokens,
                })

                write_state(file, state)

                return remaining

        # Release the shared lock before sleeping.
        print(
            f"[rate-limit] Waiting {wait:.1f}s "
            f"({reason})",
            flush=True,
        )

        time.sleep(wait)


# ============================================================
# SHARED COOLDOWN
# ============================================================

def apply_cooldown(seconds=15.0):

    seconds = float(seconds)

    if not math.isfinite(seconds):
        seconds = 15.0

    seconds = max(0.0, seconds)

    with open(RATE_FILE, "a+") as file:

        fcntl.flock(
            file,
            fcntl.LOCK_EX,
        )

        state = read_state(file)

        now = time.monotonic()

        prune_requests(state, now)

        state["cooldown_until"] = max(
            state["cooldown_until"],
            now + seconds,
        )

        write_state(file, state)
