"""Targeted historical decision replay.

No actions are submitted to the game server.
Only the selected seat's historical observations
are supplied to the agent.
"""

import argparse
import hashlib
import json
import re

from pathlib import Path
from time import perf_counter
from collections import Counter

from dotenv import load_dotenv

from examples import llm_agent as starter

from examples.werewolf_v55_agent import (
    create_agent,
)

from examples.llm.werewolf_inference import (
    parse_game_state,
)

from examples.llm.werewolf_decision_quality import (
    vote_target_from_label,
)


ROOT = Path(
    "werewolf_v54_observations"
).resolve()

OUTPUT = Path(
    "werewolf_v55_replay_results"
).resolve()

OUTPUT.mkdir(exist_ok=True)


CASES = [
    ("A", "23b77c63", 3, 1),
    ("B", "23b77c63", 3, 2),
    ("C", "23b77c63", 3, 3),
    ("D", "c8de5c19", 10, 1),
    ("E", "c8de5c19", 12, 1),
    ("F", "c8de5c19", 10, 3),
]


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def find_case(prefix, seat, day):

    directories = [
        path
        for path in ROOT.iterdir()
        if path.is_dir()
        and path.name.startswith(prefix)
    ]

    assert len(directories) == 1, (
        prefix,
        directories,
    )

    directory = directories[0] / f"seat_{seat}"

    observations = []

    for path in directory.glob("*.json"):

        if path.name.endswith(".decision.json"):
            continue

        data = json.loads(path.read_text())

        assert data["seat"] == seat

        assert data["session_id"] == (
            directories[0].name
        )

        observations.append((path, data))

    observations.sort(
        key=lambda item: (
            item[1].get("recorded_at", 0),
            item[1].get("decision_number", 0),
        )
    )

    matching = [
        (index, path, data)
        for index, (path, data)
        in enumerate(observations)
        if data["day"] == day
        and data["decision_type"] == "action"
        and data["engine_phase"] == "day_vote"
    ]

    assert len(matching) == 1, matching

    index, path, data = matching[0]

    return observations[:index], path, data


def reconstruct_state(data):

    raw = data["raw_state"]

    state = starter.GameState.from_mcp_state(
        raw,

        legal_actions={
            "actions": data["legal_actions"],
            "state_version": raw.get(
                "state_version", 0
            ),
        },
    )

    assert state.session_id == data["session_id"]

    assert len(state.legal_actions) == len(
        data["legal_actions"]
    )

    assert not state.is_terminal

    return state


def restore_history(agent, history, target):

    session = target["session_id"]

    seat = target["seat"]

    day = target["day"]

    agent.memory.reset(session)

    agent._logged_session = session

    agent._sent_messages = []

    agent._discussion_key = (session, day)

    agent._discussion_requests = 0

    agent._discussion_ended = False

    seen = set()

    for path, data in history:

        assert data["session_id"] == session

        assert data["seat"] == seat

        raw = data["raw_state"]

        agent.memory.ingest(raw)

        # Recover previously delivered messages
        # from this seat's visible message history.

        for message in raw.get(
            "new_messages", []
        ) or []:

            if message.get("type") != "chat":
                continue

            sender = message.get("sender")

            if str(sender).casefold() not in {
                str(seat),
                f"player{seat}",
            }:
                continue

            if data["day"] != day:
                continue

            text = str(
                message.get("content") or ""
            ).strip()

            if not text:
                continue

            recipients = (
                message.get("recipients") or []
            )

            identifier = message.get(
                "message_id",
                message.get(
                    "id",
                    message.get("seq"),
                ),
            )

            key = (
                str(identifier),
                text,
                tuple(map(str, recipients)),
            )

            if key in seen:
                continue

            seen.add(key)

            agent._sent_messages.append({
                "day": day,
                "recipients": recipients,
                "content": text,
                "normalized": (
                    " ".join(text.casefold().split())
                ),
            })

    agent._discussion_requests = min(
        5,
        len(agent._sent_messages),
    )


def run_case(case, *, live):

    name, prefix, seat, day = case

    history, path, data = find_case(
        prefix,
        seat,
        day,
    )

    result_path = path.with_suffix(
        ".decision.json"
    )

    historical = json.loads(
        result_path.read_text()
    )

    original_hash = file_hash(path)

    state = reconstruct_state(data)

    parsed = parse_game_state(state.raw)

    assert parsed["own_seat"] == seat

    assert parsed["day"] == day

    assert parsed["phase"] == "day_vote"

    assert parsed["own_role"] in {
        "villager", "seer"
    }

    context = starter.DecisionContext(
        session_id=data["session_id"],
        tournament_id=None,
        game_type="werewolf",
        agent_id="offline-replay",
        seat_position=seat,
    )

    agent = create_agent()

    logs = []

    def log(message):

        text = str(message)

        logs.append(text)

        print(text)

    agent._log = log

    restore_history(
        agent,
        history,
        data,
    )

    agent._remember(state)

    analysis = agent._build_analysis(state)

    old_action = historical["action"]

    old_target = vote_target_from_label(
        old_action["label"]
    )

    legal_ids = {
        action.action_id
        for action in state.legal_actions
    }

    assert str(old_action["action_id"]) in legal_ids

    print("\n" + "=" * 70)

    print("CASE:", name)

    print("Session:", data["session_id"])

    print("Seat:", seat)

    print("Day:", day)

    print("Role:", parsed["own_role"])

    print("Historical action:", old_action["label"])

    print("Prior observations:", len(history))

    print(
        "Restored own messages:",
        len(agent._sent_messages),
    )

    record = {
        "case": name,
        "session": data["session_id"],
        "seat": seat,
        "day": day,
        "role": parsed["own_role"],
        "historical_target": old_target,
        "historical_label": old_action["label"],
        "prior_observations": len(history),
        "restored_messages": len(
            agent._sent_messages
        ),
        "analysis": analysis,
    }

    if live:

        before = agent.decision_calls

        started = perf_counter()

        choice = agent._action_choice(state)

        # Execute the real LLM decision loop without
        # creating live game observations or submitting
        # actions to the game server.

        value, answer = agent._ask(
            choice,
            state,
            context,
            counter="decision_calls",
        )

        elapsed = perf_counter() - started

        requests = agent.decision_calls - before

        assert requests <= 2

        record.update({
            "provider_requests": requests,
            "elapsed_seconds": elapsed,
            "valid_response": value is not None,
            "review_triggered": any(
                "[v55-review] Reconsideration "
                in line
                and "incomplete" not in line
                for line in logs
            ),
            "logs": logs,
        })

        if value is not None:

            assert value.action_id in legal_ids

            target = vote_target_from_label(
                value.label
            )

            record.update({
                "new_target": target,
                "new_label": value.label,
                "changed": target != old_target,
                "response": answer,
            })

            print("V5.5 action:", value.label)

        else:

            print("NO VALID LLM RESPONSE")

        print("Provider requests:", requests)

        print("Elapsed:", round(elapsed, 4))

        print(
            "Review triggered:",
            record["review_triggered"],
        )

    else:

        assert agent.decision_calls == 0

        print("DRY RUN: No provider requests")

    assert file_hash(path) == original_hash

    print("Original observation integrity: PASS")

    return record


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
    )

    parser.add_argument(
        "--case",
        choices=list("ABCDEF"),
    )

    args = parser.parse_args()

    load_dotenv(".env")

    selected = [
        case
        for case in CASES
        if args.case is None
        or case[0] == args.case
    ]

    results = []

    mode = "live" if args.live else "dry"

    output = OUTPUT / (
        f"targeted_{mode}_"
        f"{args.case or 'all'}.json"
    )

    for case in selected:

        results.append(
            run_case(case, live=args.live)
        )

        output.write_text(
            json.dumps(
                results,
                indent=2,
                default=str,
            )
        )

    print("\n=== REPLAY SUMMARY ===")

    print("Mode:", mode)

    print("Cases completed:", len(results))

    print(
        "Provider requests:",
        sum(
            item.get("provider_requests", 0)
            for item in results
        ),
    )

    if args.live:

        print(
            "Valid decisions:",
            sum(
                item.get("valid_response", False)
                for item in results
            ),
        )

        print(
            "Changed decisions:",
            sum(
                item.get("changed", False)
                for item in results
            ),
        )

        print(
            "Reconsiderations:",
            sum(
                item.get("review_triggered", False)
                for item in results
            ),
        )

        for item in results:

            print(
                f"Case {item['case']}: "
                f"{item['historical_label']} -> "
                f"{item.get('new_label', 'FAILED')}"
            )

    print("Saved:", output)


if __name__ == "__main__":
    main()
