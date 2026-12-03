"""Targeted Pokemon V9 historical decision replay.

Uses only the original current-seat observation and
current-match draft memory.

Does not connect to the AltruAgent game server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import load_dotenv

from altruagent import (
    GameState,
    DecisionContext,
    WithReasoning,
)

from examples.pokemon_v9_agent import (
    PokemonV9Agent,
)

from examples.llm.providers import (
    provider_from_env,
)


ROOT = Path(__file__).resolve().parent

OBSERVATIONS = ROOT / "v7_debug_observations"

CASES = {

    "milotic_turn5": (
        "4a536246-45fc-4de2-8a63-1f2527a32639"
        "/seat_0/6_moving.json"
    ),

    "landorus_turn1": (
        "c174b7e2-3c17-414d-85ca-c74aeb22d2de"
        "/seat_1/1_moving.json"
    ),

    "landorus_turn2": (
        "c174b7e2-3c17-414d-85ca-c74aeb22d2de"
        "/seat_1/2_moving.json"
    ),
}


class RecordingProvider:

    def __init__(self, provider=None):

        self.provider = provider

        self.records = []

    def complete_structured(
        self,
        messages,
        kind,
        schema,
        **kwargs,
    ):

        prompt = json.loads(
            messages[1]["content"]
        )

        candidates = prompt.get(
            "tactical_candidates", []
        )

        record = {

            "kind": kind,

            "prompt_chars": sum(
                len(message["content"])
                for message in messages
            ),

            "candidate_interface": bool(
                candidates
            ),

            "candidates": deepcopy(candidates),

            "simulation_context": deepcopy(
                prompt.get("simulation_context")
            ),

            "protection_guidance": deepcopy(
                prompt.get("protection_guidance")
            ),

            "schema": deepcopy(schema),

            "messages": deepcopy(messages),
        }

        self.records.append(record)

        print(
            "\n[replay] Provider request",
            len(self.records),
        )

        print(
            "[replay] Candidate interface:",
            bool(candidates),
        )

        print(
            "[replay] Prompt characters:",
            record["prompt_chars"],
        )

        for candidate in candidates:

            print(
                "[replay] Candidate:",
                json.dumps(candidate),
            )

        if self.provider is None:

            if not candidates:

                raise RuntimeError(
                    "Mock replay requires a working "
                    "candidate interface."
                )

            # Mock mode selects C1 only to test
            # plumbing. It is not a strategy test.

            answer = {

                "candidate_id": (
                    candidates[0]["candidate_id"]
                ),

                "slot_0": None,

                "slot_1": None,

                "reasoning_summary": (
                    "Mock candidate mapping test."
                ),
            }

        else:

            answer = self.provider.complete_structured(
                messages,
                kind,
                schema,
                **kwargs,
            )

        record["answer"] = deepcopy(answer)

        print(
            "[replay] Model answer:",
            json.dumps(answer),
        )

        return answer


def replay(name, live=False):

    path = OBSERVATIONS / CASES[name]

    original_bytes = path.read_bytes()

    original_hash = hashlib.sha256(
        original_bytes
    ).hexdigest()

    data = json.loads(original_bytes)

    raw = deepcopy(data["raw_state"])

    observation = raw["observation"]

    seat = int(
        path.parent.name.split("_")[-1]
    )

    state = GameState.from_mcp_state(raw)

    context = DecisionContext(

        session_id=state.session_id,

        tournament_id=None,

        game_type=raw["game_type"],

        agent_id="offline-replay",

        seat_position=seat,
    )

    assert state.phase == "moving"

    assert not any(
        observation.get("force_switch") or []
    )

    assert state.legal_actions

    provider = RecordingProvider(

        provider_from_env()
        if live
        else None
    )

    logs = []

    def log(message):

        logs.append(str(message))

        print(message)

    agent = PokemonV9Agent(
        provider,
        log=log,
    )

    assert agent._candidate_selection_enabled

    assert not agent._card_recovery_enabled

    # Restore only the cards observed by this
    # seat in the original current match.

    agent._draft_memory.reset(
        state.session_id
    )

    agent._draft_memory.cards = deepcopy(
        data["draft_cards"]
    )

    agent._draft_memory.ambiguous_species = set(
        data.get("ambiguous_species", [])
    )

    agent._predictive_session = (

        raw["session_id"],

        seat,
    )

    print("\n" + "=" * 70)

    print("CASE:", name)

    print("Source:", path)

    print("Turn:", observation.get("turn"))

    print("Seat:", seat)

    print("Legal actions:", len(state.legal_actions))

    print(
        "Restored draft cards:",
        len(agent._draft_memory.cards),
    )

    print(
        "Mode:",
        "GEMINI" if live else "MOCK",
    )

    print("=" * 70)

    started = perf_counter()

    # The predictive agent saves snapshots.
    # Isolate these writes from our original data.

    original_cwd = Path.cwd()

    try:

        with TemporaryDirectory(
            prefix="pokemon-v9-replay-"
        ) as temporary:

            os.chdir(temporary)

            decision = agent.choose_action(
                state,
                context,
            )

    finally:

        os.chdir(original_cwd)

    elapsed = perf_counter() - started

    if isinstance(decision, WithReasoning):

        action = decision.action

        reasoning = decision.reasoning_summary

    else:

        action = decision

        reasoning = None

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == original_hash

    assert agent._draft_memory.cards == (
        data["draft_cards"]
    )

    assert agent._draft_memory.ambiguous_species == (
        set(data.get("ambiguous_species", []))
    )

    result = {

        "case": name,

        "source": str(path),

        "source_hash": original_hash,

        "turn": observation.get("turn"),

        "seat": seat,

        "live": live,

        "action": action,

        "reasoning_summary": reasoning,

        "elapsed_seconds": round(elapsed, 4),

        "provider_requests": len(
            provider.records
        ),

        "candidate_interface_used": any(

            record["candidate_interface"]

            for record in provider.records
        ),

        "reconsiderations": sum(

            "[v9] Tactical reconsideration:" in line

            for line in logs
        ),

        "fallback_mentions": sum(

            "FALLBACK" in line

            for line in logs
        ),

        "records": provider.records,

        "logs": logs,
    }

    print("\n=== FINAL DECISION ===")

    for key in (

        "case",

        "turn",

        "action",

        "reasoning_summary",

        "elapsed_seconds",

        "provider_requests",

        "candidate_interface_used",

        "reconsiderations",

        "fallback_mentions",
    ):

        print(
            f"{key}:",
            result[key],
        )

    print("Original observation integrity: PASS")
    print("Draft memory integrity: PASS")

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="Use actual Gemini API.",
    )

    parser.add_argument(

        "--case",

        choices=[
            *CASES,
            "all",
        ],

        default="all",
    )

    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    selected_cases = (

        list(CASES)

        if args.case == "all"

        else [args.case]
    )

    output_dir = (

        ROOT

        / "v9_targeted_results"

        / ("live" if args.live else "mock")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for name in selected_cases:

        result = replay(

            name,

            live=args.live,
        )

        output = output_dir / f"{name}.json"

        output.write_text(

            json.dumps(
                result,
                indent=2,
                default=str,
            )
        )

        results.append(result)

        print("Saved:", output)

    print("\n=== TARGETED REPLAY SUMMARY ===")

    for result in results:

        print(

            result["case"],

            "| Candidate interface:",
            result["candidate_interface_used"],

            "| Requests:",
            result["provider_requests"],

            "| Reconsiderations:",
            result["reconsiderations"],

            "| Seconds:",
            result["elapsed_seconds"],

            "| Fallbacks:",
            result["fallback_mentions"],
        )

    print(

        "Actual API requests:",

        sum(
            r["provider_requests"]
            for r in results
        ) if args.live else 0,
    )


if __name__ == "__main__":

    main()
