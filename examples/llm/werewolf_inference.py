
"""Probabilistic role inference for Werewolf.

Uses confirmed role information, combinatorial enumeration,
and heuristic voting evidence to estimate wolf probabilities.

No external dependencies or LLM calls are required.
"""

from __future__ import annotations

import math
import re

from collections import Counter
from itertools import combinations


# ============================================================
# CONFIGURATION
# ============================================================

# Default role configurations supported by GAMES.md
# and our previously verified 8-player observations.
# Explicit role counts and known wolf teammates
# take precedence when available.
DEFAULT_WOLF_COUNTS = {
    7: 2,
    8: 2,
    10: 2,
    12: 3,
    13: 3,
    14: 3,
    15: 3,
    16: 4,
}

# Heuristic log-weight adjustments.
# These are tunable assumptions, not learned parameters.

WOLF_VOTES_FOR_WOLF = -0.65

WOLF_VOTES_FOR_NONWOLF = 0.20

WOLF_VOTES_TO_ELIMINATE_NONWOLF = 0.35

WOLF_ABSTAINS = 0.25


# ============================================================
# PRIVATE OBSERVATION PARSING
# ============================================================

def normalize_role(role):

    role = str(role).strip().lower()

    if role in {"wolf", "werewolf"}:
        return "wolf"

    if role in {"villager", "seer"}:
        return role

    return "unknown"


def extract_role(observation):

    if isinstance(observation, dict):
        return normalize_role(
            observation.get("role", "")
        )

    match = re.search(
        r"Your role:\s*(WEREWOLF|WOLF|SEER|VILLAGER)\b",
        str(observation),
        re.IGNORECASE,
    )

    if not match:
        return "unknown"

    return normalize_role(match.group(1))


def extract_investigations(observation):

    results = {}

    match = re.search(
        r"^Your investigations:\s*([^\n]+)",
        str(observation),
        re.IGNORECASE | re.MULTILINE,
    )

    if not match:
        return results

    for seat, role in re.findall(
        r"Player(\d+)\s+is\s+(villager|wolf|werewolf|seer)\b",
        match.group(1),
        re.IGNORECASE,
    ):

        results[int(seat)] = normalize_role(role)

    return results


def extract_fellow_wolves(observation):

    match = re.search(
        r"^Your fellow wolves:\s*([^\n]+)",
        str(observation),
        re.IGNORECASE | re.MULTILINE,
    )

    if not match:
        return []

    return sorted({
        int(seat)
        for seat in re.findall(
            r"Player(\d+)",
            match.group(1),
            re.IGNORECASE,
        )
    })


# ============================================================
# PUBLIC GAME STATE PARSING
# ============================================================

def build_player_mapping(raw):

    mapping = {}

    for player in raw.get("players", []):

        if "name" not in player:
            continue

        if "position" not in player:
            continue

        mapping[player["name"]] = int(
            player["position"]
        )

    return mapping


def resolve_seat(value, mapping):

    if isinstance(value, int):
        return value

    if not isinstance(value, str):
        return None

    if value in mapping:
        return mapping[value]

    match = re.fullmatch(
        r"Player(\d+)",
        value.strip(),
        re.IGNORECASE,
    )

    if match:
        return int(match.group(1))

    if value.strip().isdigit():
        return int(value.strip())

    return None


def parse_game_state(raw):

    observation = raw.get("observation", "")

    game_state = raw.get("game_state") or {}

    mapping = build_player_mapping(raw)

    all_seats = sorted(mapping.values())

    own_seat = raw.get("your_position")

    if own_seat is not None:
        own_seat = int(own_seat)

    role = extract_role(observation)

    investigations = extract_investigations(
        observation
    )

    fellow_wolves = extract_fellow_wolves(
        observation
    )

    alive = []

    for name in game_state.get("alive", []):

        seat = resolve_seat(name, mapping)

        if seat in all_seats:
            alive.append(seat)

    alive = sorted(set(alive))

    dead = {}

    for record in game_state.get("dead", []):

        seat = resolve_seat(
            record.get("player"),
            mapping,
        )

        if seat not in all_seats:
            continue

        dead[seat] = {
            "role": normalize_role(
                record.get("role")
            ),

            "day": record.get("day"),

            "cause": record.get("cause"),
        }

    vote_history = []

    for record in game_state.get(
        "vote_history", []
    ):

        votes = {}

        abstentions = []

        for voter_name, target_name in (
            record.get("votes") or {}
        ).items():

            voter = resolve_seat(
                voter_name,
                mapping,
            )

            target = resolve_seat(
                target_name,
                mapping,
            )

            if voter not in all_seats:
                continue

            if target in all_seats:
                votes[voter] = target

            elif (
                isinstance(target_name, str)
                and target_name.strip().lower()
                == "abstain"
            ):
                abstentions.append(voter)

        eliminated = resolve_seat(
            record.get("eliminated"),
            mapping,
        )

        vote_history.append({
            "day": record.get("day"),

            "votes": votes,

            "abstentions": abstentions,

            "eliminated": eliminated,
        })

    return {
        "session_id": raw.get("session_id"),

        "day": game_state.get("day"),

        "phase": game_state.get("phase"),

        "own_seat": own_seat,

        "own_role": role,

        "all_seats": all_seats,

        "alive": alive,

        "dead": dead,

        "investigations": investigations,

        "fellow_wolves": fellow_wolves,

        "vote_history": vote_history,
    }


# ============================================================
# ROLE CONSTRAINTS
# ============================================================

def confirmed_roles(parsed):

    known = {}

    # Publicly revealed roles.
    for seat, record in parsed["dead"].items():

        role = record["role"]

        if role != "unknown":
            known[seat] = role

    # Our own role.
    own_seat = parsed["own_seat"]

    own_role = parsed["own_role"]

    if (
        own_seat is not None
        and own_role != "unknown"
    ):
        known[own_seat] = own_role

    # Private seer information.
    if own_role == "seer":

        for seat, role in (
            parsed["investigations"].items()
        ):

            if role == "unknown":
                continue

            # Preserve a publicly revealed exact role.
            if seat not in known:
                known[seat] = role

    # Private wolf teammate information.
    if own_role == "wolf":

        for seat in parsed["fellow_wolves"]:

            known[seat] = "wolf"

    return known


def resolve_wolf_count(
    parsed,
    initial_wolves=None,
):

    if initial_wolves is not None:

        return int(initial_wolves)

    # Wolf observations identify teammates directly.
    if parsed["own_role"] == "wolf":

        return len({
            parsed["own_seat"],
            *parsed["fellow_wolves"],
        })

    # Standard configurations used in our project.
    return DEFAULT_WOLF_COUNTS.get(
        len(parsed["all_seats"])
    )


# ============================================================
# COMBINATORIAL INFERENCE
# ============================================================

def enumerate_configurations(
    parsed,
    initial_wolves,
):

    known = confirmed_roles(parsed)

    confirmed_wolves = {
        seat
        for seat, role in known.items()
        if role == "wolf"
    }

    confirmed_nonwolves = {
        seat
        for seat, role in known.items()
        if role in {"villager", "seer"}
    }

    unknown = [
        seat
        for seat in parsed["all_seats"]
        if seat not in confirmed_wolves
        and seat not in confirmed_nonwolves
    ]

    remaining = (
        initial_wolves
        - len(confirmed_wolves)
    )

    if remaining < 0:
        return []

    if remaining > len(unknown):
        return []

    configurations = []

    for extra in combinations(
        unknown,
        remaining,
    ):

        configurations.append(
            frozenset(
                confirmed_wolves.union(extra)
            )
        )

    return configurations


def configuration_log_weight(
    configuration,
    parsed,
):

    score = 0.0

    for round_record in parsed["vote_history"]:

        votes = round_record["votes"]

        eliminated = round_record["eliminated"]

        for voter, target in votes.items():

            if voter not in configuration:
                continue

            if target in configuration:

                # Wolves may vote against allies,
                # but assign this a modest penalty.
                score += WOLF_VOTES_FOR_WOLF

            else:

                score += WOLF_VOTES_FOR_NONWOLF

                if target == eliminated:

                    score += (
                        WOLF_VOTES_TO_ELIMINATE_NONWOLF
                    )

        for voter in round_record["abstentions"]:

            if voter in configuration:

                score += WOLF_ABSTAINS

    return score


def calculate_probabilities(
    configurations,
    parsed,
    weighted=True,
):

    if not configurations:
        return {}

    if weighted:

        log_weights = [
            configuration_log_weight(c, parsed)
            for c in configurations
        ]

    else:

        log_weights = [
            0.0 for _ in configurations
        ]

    # Numerical stability.
    maximum = max(log_weights)

    weights = [
        math.exp(w - maximum)
        for w in log_weights
    ]

    total_weight = sum(weights)

    probabilities = {
        seat: 0.0
        for seat in parsed["all_seats"]
    }

    for configuration, weight in zip(
        configurations,
        weights,
    ):

        for seat in configuration:

            probabilities[seat] += (
                weight / total_weight
            )

    # Protect against minor floating-point errors.
    return {
        seat: min(1.0, max(0.0, probability))
        for seat, probability in probabilities.items()
    }


# ============================================================
# VOTING ANALYSIS
# ============================================================

def analyze_votes(parsed):

    known = confirmed_roles(parsed)

    statistics = {}

    for seat in parsed["all_seats"]:

        statistics[seat] = {
            "votes_cast": 0,

            "votes_received": 0,

            "votes_against_known_wolves": 0,

            "votes_against_known_nonwolves": 0,

            "votes_against_unknown": 0,

            "abstentions": 0,

            "voting_history": [],
        }

    for record in parsed["vote_history"]:

        for voter, target in record["votes"].items():

            statistics[voter]["votes_cast"] += 1

            statistics[target]["votes_received"] += 1

            target_role = known.get(
                target,
                "unknown",
            )

            if target_role == "wolf":

                statistics[voter][
                    "votes_against_known_wolves"
                ] += 1

            elif target_role in {"villager", "seer"}:

                statistics[voter][
                    "votes_against_known_nonwolves"
                ] += 1

            else:

                statistics[voter][
                    "votes_against_unknown"
                ] += 1

            statistics[voter]["voting_history"].append({
                "day": record["day"],

                "target": target,

                "target_known_role": target_role,
            })

        for seat in record["abstentions"]:

            statistics[seat]["abstentions"] += 1

    return statistics


def analyze_no_elimination_streak(parsed):

    streak = 0

    resignation_days = {
        record["day"]
        for record in parsed["dead"].values()
        if record["cause"] == "resigned"
    }

    for record in reversed(
        parsed["vote_history"]
    ):

        if record["eliminated"] is not None:
            break

        if record["day"] in resignation_days:
            break

        streak += 1

    return streak


# ============================================================
# ENDGAME ANALYSIS
# ============================================================

def analyze_endgame(
    parsed,
    initial_wolves,
):

    wolves_dead = sum(
        record["role"] == "wolf"
        for record in parsed["dead"].values()
    )

    wolves_alive = (
        initial_wolves - wolves_dead
    )

    living = len(parsed["alive"])

    nonwolves_alive = (
        living - wolves_alive
    )

    parity_gap = (
        nonwolves_alive - wolves_alive
    )

    return {
        "living_players": living,

        "living_wolves": wolves_alive,

        "living_nonwolves": nonwolves_alive,

        "parity_gap": parity_gap,

        "nonwolf_eliminations_until_parity": max(
            0,
            parity_gap,
        ),

        "wrong_day_vote_causes_parity": (
            parity_gap == 1
        ),

        "wrong_vote_plus_night_causes_parity": (
            0 < parity_gap <= 2
        ),

        "no_elimination_streak": (
            analyze_no_elimination_streak(parsed)
        ),
    }


# ============================================================
# TARGET RANKING
# ============================================================

def binary_entropy(probability):

    p = float(probability)

    if p <= 0.0 or p >= 1.0:
        return 0.0

    return -(
        p * math.log2(p)
        + (1 - p) * math.log2(1 - p)
    )


def rank_investigation_targets(
    parsed,
    probabilities,
):

    known = confirmed_roles(parsed)

    rankings = []

    for seat in parsed["alive"]:

        if seat == parsed["own_seat"]:
            continue

        if seat in known:
            continue

        if seat not in probabilities:
            continue

        probability = probabilities[seat]

        rankings.append({
            "seat": seat,

            "wolf_probability": round(
                probability,
                4,
            ),

            "information_gain_bits": round(
                binary_entropy(probability),
                4,
            ),
        })

    rankings.sort(
        key=lambda item: (
            item["information_gain_bits"]
        ),
        reverse=True,
    )

    return rankings


def rank_voting_targets(
    parsed,
    probabilities,
):

    rankings = []

    for seat in parsed["alive"]:

        if seat == parsed["own_seat"]:
            continue

        if seat not in probabilities:
            continue

        probability = probabilities[seat]

        if parsed["own_role"] == "wolf":

            priority = 1 - probability

        else:

            priority = probability

        rankings.append({
            "seat": seat,

            "wolf_probability": round(
                probability,
                4,
            ),

            "faction_target_score": round(
                priority,
                4,
            ),
        })

    rankings.sort(
        key=lambda item: (
            item["faction_target_score"]
        ),
        reverse=True,
    )

    return rankings


# ============================================================
# COMPLETE ANALYSIS
# ============================================================

def analyze_werewolf(
    raw,
    initial_wolves=None,
):

    parsed = parse_game_state(raw)

    known = confirmed_roles(parsed)

    wolf_count = resolve_wolf_count(
        parsed,
        initial_wolves,
    )

    result = {
        "day": parsed["day"],

        "phase": parsed["phase"],

        "own_seat": parsed["own_seat"],

        "own_role": parsed["own_role"],

        "confirmed_roles": known,

        "living_players": parsed["alive"],

        "revealed_deaths": parsed["dead"],

        "private_investigations": (
            parsed["investigations"]
        ),

        "fellow_wolves": parsed["fellow_wolves"],

        "voting_statistics": analyze_votes(parsed),

        "initial_wolf_count": wolf_count,
    }

    if wolf_count is None:

        result["warning"] = (
            "Unknown starting wolf count. "
            "Probabilistic inference skipped."
        )

        return result

    configurations = enumerate_configurations(
        parsed,
        wolf_count,
    )

    if not configurations:

        result["warning"] = (
            "No configurations satisfy the "
            "current role constraints."
        )

        return result

    unweighted = calculate_probabilities(
        configurations,
        parsed,
        weighted=False,
    )

    weighted = calculate_probabilities(
        configurations,
        parsed,
        weighted=True,
    )

    result.update({

        "possible_configurations": len(
            configurations
        ),

        "constraint_only_probabilities": {
            seat: round(p, 4)
            for seat, p in unweighted.items()
        },

        "weighted_wolf_probabilities": {
            seat: round(p, 4)
            for seat, p in weighted.items()
        },

        "endgame": analyze_endgame(
            parsed,
            wolf_count,
        ),

        "recommended_vote_targets": (
            rank_voting_targets(
                parsed,
                weighted,
            )
        ),

        "recommended_investigation_targets": (
            rank_investigation_targets(
                parsed,
                weighted,
            )
            if parsed["own_role"] == "seer"
            else []
        ),

        "probability_note": (
            "Constraint-only probabilities assume "
            "uniform feasible role assignments. "
            "Weighted probabilities use uncalibrated "
            "heuristic voting evidence and should "
            "not be treated as established facts."
        ),
    })

    return result
