"""Offline integration tests for V5.5 vote reconsideration."""

import json

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from examples import llm_agent as starter

from examples.werewolf_v55_agent import (
    WerewolfV55Agent,
)

from examples.werewolf_v54_agent import (
    WerewolfV54Agent,
)

from test_werewolf_v55_decision_quality import (
    make_parsed,
    make_joint,
)


class MockClock:

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class MockProvider:

    def __init__(self, responses, clock, delays=None):

        self.responses = list(responses)
        self.clock = clock
        self.delays = delays or []
        self.calls = []

    def complete_structured(
        self,
        messages,
        kind,
        schema,
        *,
        timeout=None,
    ):

        index = len(self.calls)

        self.calls.append({
            "messages": deepcopy(messages),
            "kind": kind,
            "schema": deepcopy(schema),
            "timeout": timeout,
        })

        if index < len(self.delays):
            self.clock.advance(
                self.delays[index]
            )

        if index >= len(self.responses):
            raise AssertionError(
                "Unexpected extra provider request"
            )

        response = self.responses[index]

        if isinstance(response, Exception):
            raise response

        return deepcopy(response)


def answer(target):

    return {
        "action_id": str(target),
        "reasoning_summary": "Mock strategic decision.",
    }


def make_state():

    actions = [
        SimpleNamespace(
            action_id=str(seat),
            label=f"Vote Player{seat}",
            input={"action_id": str(seat)},
        )
        for seat in range(16)
        if seat != 3
    ]

    actions.append(
        SimpleNamespace(
            action_id="16",
            label="Abstain",
            input={"action_id": "16"},
        )
    )

    return SimpleNamespace(
        raw={
            "session_id": "mock-review",
            "your_position": 3,
            "phase": "moving",
        },
        phase="moving",
        legal_actions=actions,
    )


def run_case(
    name,
    responses,
    expected_action,
    expected_calls,
    *,
    role="villager",
    version="v55",
    delays=None,
    phase="day_vote",
    expect_review=False,
    expect_retention=False,
):

    clock = MockClock()

    provider = MockProvider(
        responses,
        clock,
        delays,
    )

    agent_class = (
        WerewolfV55Agent
        if version == "v55"
        else WerewolfV54Agent
    )

    agent = agent_class(provider)

    agent._clock = clock

    logs = []

    agent._log = logs.append

    parsed = make_parsed(role)
    parsed["phase"] = phase

    analysis = {
        "inference": {
            "endgame": {},
        },
        "v5_analysis": {
            "available": True,
            "joint_inference": make_joint(),
        },
    }

    state = make_state()

    context = SimpleNamespace(
        game_type="werewolf",
        seat_position=3,
        session_id="mock-review",
    )

    choice = starter._discrete_choice(
        state.legal_actions
    )

    # Isolate the actual request and validation
    # loop from unrelated state parsing.

    with patch(
        "examples.werewolf_advanced_agent.parse_game_state",
        return_value=parsed,
    ), patch(
        "examples.werewolf_v5_agent.parse_game_state",
        return_value=parsed,
    ), patch.object(
        agent,
        "_remember",
    ), patch.object(
        agent,
        "_build_analysis",
        return_value=deepcopy(analysis),
    ):

        value, response = agent._ask(
            choice,
            state,
            context,
            counter="decision_calls",
        )

    assert value is not None, name

    assert value.action_id == str(
        expected_action
    ), (name, value.action_id)

    assert len(provider.calls) == (
        expected_calls
    ), (name, len(provider.calls))

    assert agent.decision_calls == (
        expected_calls
    )

    review_logged = any(
        "[v55-review] Reconsideration " in line
        and "incomplete" not in line
        for line in logs
    )

    assert review_logged == expect_review, (
        name,
        logs,
    )

    retained = any(
        "retaining original legal decision" in line
        for line in logs
    )

    assert retained == expect_retention, (
        name,
        logs,
    )

    assert response["reasoning_summary"] == (
        "Selected a legal action "
        "using the available evidence."
    )

    assert all(
        call["timeout"] is not None
        and 0 < call["timeout"] <= 12.0
        for call in provider.calls
    )

    if expect_review:

        retry_messages = provider.calls[1][
            "messages"
        ]

        review_content = json.loads(
            retry_messages[-1]["content"]
        )

        assert review_content[
            "decision_quality_review"
        ]

    print(
        f"PASS | {name} "
        f"| Calls={len(provider.calls)} "
        f"| Final={value.action_id}"
    )


def main():

    run_case(
        "Good initial vote",
        [answer(0)],
        0, 1,
    )

    run_case(
        "Questionable vote revised",
        [answer(2), answer(0)],
        0, 2,
        expect_review=True,
    )

    run_case(
        "LLM retains original vote",
        [answer(2), answer(2)],
        2, 2,
        expect_review=True,
    )

    run_case(
        "Reconsideration provider failure",
        [
            answer(2),
            starter.ProviderError(
                "Simulated provider failure"
            ),
        ],
        2, 2,
        expect_review=True,
        expect_retention=True,
    )

    run_case(
        "Reconsideration invalid response",
        [answer(2), answer(99)],
        2, 2,
        expect_review=True,
        expect_retention=True,
    )

    run_case(
        "Insufficient time for reconsideration",
        [answer(2)],
        2, 1,
        delays=[13.0],
    )

    run_case(
        "Wolf behavior unchanged",
        [answer(2)],
        2, 1,
        role="wolf",
    )

    run_case(
        "Initial invalid answer retried",
        [answer(99), answer(0)],
        0, 2,
    )

    run_case(
        "Validation retry consumes review opportunity",
        [answer(99), answer(2)],
        2, 2,
    )

    run_case(
        "V5.4 remains opted out",
        [answer(2)],
        2, 1,
        version="v54",
    )

    run_case(
        "Night investigation excluded",
        [answer(2)],
        2, 1,
        role="seer",
        phase="night_seer",
    )

    print("\n=== INTEGRATION SUMMARY ===")
    print("Tests passed: 11")
    print("Actual API requests: 0")


if __name__ == "__main__":
    main()
