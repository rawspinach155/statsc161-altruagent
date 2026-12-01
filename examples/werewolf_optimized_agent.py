
"""Optimized Werewolf agent (V4).

Extends V3 with:
- Adaptive discussion participation
- Semantic repetition detection
- Explicit voting coordination
- Role-specific communication objectives
- More compact analytical prompts
- Local action logging

Gemini remains responsible for gameplay decisions.
"""

from __future__ import annotations

import re

from dotenv import load_dotenv

from examples import llm_agent as starter

from examples.llm.providers import (
    provider_from_env,
)

from examples.llm.werewolf_inference import (
    parse_game_state,
)

from examples.werewolf_llm_agent import (
    StrategyProvider,
)

from examples.werewolf_strategic_agent import (
    WEREWOLF_STRATEGY,
)

from examples.werewolf_advanced_agent import (
    WerewolfAdvancedAgent,
    ADVANCED_STRATEGY,
)


# ============================================================
# CONFIGURATION
# ============================================================

MIN_STANDARD_MESSAGES = 2

MIN_CRITICAL_MESSAGES = 3

SIMILARITY_THRESHOLD = 0.70


# ============================================================
# OPTIMIZED STRATEGY
# ============================================================

OPTIMIZED_STRATEGY = """

==================================================
OPTIMIZED COMMUNICATION POLICY
==================================================

These instructions refine the earlier discussion
strategy and take precedence where they conflict.

Communication is a strategic resource.

Your goal is to influence useful voting decisions,
not merely to describe the need for discussion.

Avoid generic greetings and filler.

Do not repeatedly say:
- Let's hear from everyone.
- Let's review the voting history.
- Let's look for suspicious behavior.
- We should coordinate our votes.

Instead, perform the analysis yourself and
communicate specific conclusions.

Each message must accomplish something new.

Useful communication objectives:
1. Ask a specific player an informative question.
2. Present concrete evidence about a suspect.
3. Respond to a claim or conflicting statement.
4. Propose a specific voting target.
5. Establish or revise a voting agreement.

When evidence is limited, acknowledge uncertainty.
Do not invent accusations to satisfy a message quota.

==================================================
DAY 1 STRATEGY
==================================================

There may be very little reliable evidence.

Do not interpret silence, speaking order, or
generic messages as strong evidence of being a wolf.

Ask players to explain their proposed targets.

Distinguish actual accusations from tentative
observations.

Try to establish a viable voting coalition,
but do not portray speculation as certainty.

==================================================
VILLAGE VOTING STRATEGY
==================================================

Consider three factors:

1. Probability that the target is a wolf.
2. Reliability of the evidence supporting that target.
3. Feasibility of coordinating enough votes.

A highly suspicious player is not necessarily the
best elimination target if nobody else will vote
for them.

However, never abandon a confirmed wolf merely
because another player is more popular.

Do not treat a vote against a villager as proof
that the voter is a wolf.

Consider patterns across multiple players,
including coordinated voting, changing claims,
and inconsistent statements.

==================================================
CRITICAL ROUNDS
==================================================

A parity gap of one or two requires particular care.

If an incorrect elimination or a failed
elimination could allow wolves to win,
do not waste discussion opportunities.

State a specific proposed target and explain why.

Encourage other players to commit to that target.

If credible new information appears,
revise your recommendation.

Avoid splitting the village across several
different targets unnecessarily.

Your final vote should generally match your
most recent credible public recommendation,
unless new evidence justifies a change.

==================================================
SEER STRATEGY
==================================================

Avoid investigating already checked players.

Finding a wolf is especially valuable when
the village is approaching parity.

Information gain is useful, but maximizing
entropy is not always the best tactical choice.

If a wolf is confirmed, consider whether
revealing the result will secure an elimination.

When disclosure is necessary:
- State the actual investigation result.
- Recommend the confirmed wolf as the target.
- Build support for that elimination.

Do not automatically repeat your seer identity
in every subsequent message.

Do not reveal information unnecessarily when
doing so exposes you without improving the
village's position.

Never invent investigation results.

==================================================
WOLF COORDINATION
==================================================

When a living teammate is available,
consider an early private coordination message.

Prefer actionable proposals over vague questions.

For example:
"Let's both vote Player4 today. Can you support
that target?"

Do not assume that silence means agreement.

If teammates suggest different targets,
resolve the disagreement where possible.

When parity is within reach, concentrate votes
on a viable non-wolf target.

Maintain a credible public position without
exposing private coordination.

==================================================
REPETITION AND PRIVACY
==================================================

Review your own recent messages before speaking.

Do not repeat the same question or accusation
using slightly different wording.

If a player has not answered, use the next
opportunity to advance the discussion rather
than asking exactly the same question again.

Public reasoning summaries must remain neutral.

Private analysis, confirmed hidden roles,
investigation results, and wolf teammate identities
must never appear in public reasoning summaries.

Intentional in-game seer disclosure through
a discussion message is allowed when strategic.

Always follow the legal action schema.
"""


# ============================================================
# MESSAGE SIMILARITY
# ============================================================

STOPWORDS = {
    "the", "a", "an", "to", "of", "and",
    "or", "is", "are", "was", "were",
    "be", "we", "i", "you", "our",
    "your", "it", "this", "that",
    "for", "on", "in", "with",
    "should", "could", "would",
    "let", "lets", "us", "please",
}


def normalize_message(text):

    text = str(text).casefold()

    # Treat Player 3 and Player3 identically.
    text = re.sub(
        r"\bplayer\s+(\d+)\b",
        r"player\1",
        text,
    )

    words = re.findall(
        r"[a-z0-9]+",
        text,
    )

    return {
        word
        for word in words
        if word not in STOPWORDS
    }


def message_similarity(first, second):

    first_words = normalize_message(first)

    second_words = normalize_message(second)

    union = first_words | second_words

    if not union:
        return 0.0

    intersection = (
        first_words & second_words
    )

    return len(intersection) / len(union)


# ============================================================
# COMMUNICATION POLICY
# ============================================================

def minimum_messages_required(
    parsed,
    inference,
):

    endgame = inference.get(
        "endgame",
        {},
    )

    gap = endgame.get("parity_gap")

    role = parsed["own_role"]

    if (
        isinstance(gap, int)
        and 0 < gap <= 2
    ):

        return MIN_CRITICAL_MESSAGES

    if role == "wolf":

        return MIN_STANDARD_MESSAGES

    if role in {"villager", "seer"}:

        return MIN_STANDARD_MESSAGES

    return 0


def select_communication_objective(
    parsed,
    inference,
    sent_messages,
):

    role = parsed["own_role"]

    count = len(sent_messages)

    endgame = inference.get(
        "endgame",
        {},
    )

    gap = endgame.get("parity_gap", 99)

    critical = (
        isinstance(gap, int)
        and 0 < gap <= 2
    )

    if role == "wolf":

        living_teammates = (
            set(parsed["fellow_wolves"])
            & set(parsed["alive"])
        )

        contacted = {
            recipient

            for message in sent_messages

            for recipient in message[
                "recipients"
            ]
        }

        uncontacted = (
            living_teammates - contacted
        )

        if uncontacted:

            return (
                "Consider a private message "
                "to an uncontacted living "
                "teammate, proposing a specific "
                "non-wolf voting target."
            )

    if role == "seer":

        known_wolves = [
            seat

            for seat, found_role in
            parsed["investigations"].items()

            if found_role == "wolf"

            and seat in parsed["alive"]
        ]

        if known_wolves and count == 0:

            return (
                "Consider organizing an "
                "elimination of a confirmed "
                f"living wolf: {known_wolves}. "
                "Balance disclosure against "
                "survival and urgency."
            )

    if critical:

        if count == 0:

            return (
                "Identify a viable voting "
                "target using the strongest "
                "available evidence."
            )

        if count == 1:

            return (
                "Seek explicit support for "
                "a specific voting target."
            )

        return (
            "Respond to new evidence, resolve "
            "disagreement, or establish your "
            "final voting recommendation."
        )

    if count == 0:

        return (
            "Make a substantive contribution. "
            "Ask a targeted question or present "
            "specific evidence."
        )

    if count == 1:

        return (
            "Respond to another player's "
            "statement or propose a specific "
            "voting target."
        )

    return (
        "Contribute new information, respond "
        "to a claim, or end discussion if "
        "further communication is not useful."
    )


# ============================================================
# OPTIMIZED AGENT
# ============================================================

class WerewolfOptimizedAgent(
    WerewolfAdvancedAgent
):

    def _build_analysis(self, state):

        analysis = super()._build_analysis(
            state
        )

        inference = analysis.get(
            "inference",
            {},
        )

        discussion = analysis.get(
            "discussion_memory",
            {},
        )

        # Keep compact voting summaries.
        for statistics in inference.get(
            "voting_statistics",
            {},
        ).values():

            statistics.pop(
                "voting_history",
                None,
            )

        # Raw game_state already contains complete
        # voting history and revealed deaths.
        inference.pop(
            "revealed_deaths",
            None,
        )

        # Remove less useful repetitive profile
        # information.
        for profile in discussion.get(
            "player_profiles",
            {},
        ).values():

            profile.pop(
                "mentioned_players",
                None,
            )

            profile.pop(
                "recent_public_statements",
                None,
            )

            profile[
                "reported_role_claims"
            ] = profile.get(
                "reported_role_claims",
                [],
            )[-4:]

            profile[
                "possible_vote_commitments"
            ] = profile.get(
                "possible_vote_commitments",
                [],
            )[-4:]

        # Preserve recent conversation context.
        discussion[
            "recent_public_messages"
        ] = discussion.get(
            "recent_public_messages",
            [],
        )[-16:]

        discussion[
            "recent_private_messages"
        ] = discussion.get(
            "recent_private_messages",
            [],
        )[-8:]

        # Remove duplicate normalized copies
        # of our own messages from the prompt.
        analysis[
            "own_recent_messages"
        ] = [
            {
                "day": item["day"],
                "recipients": item["recipients"],
                "content": item["content"],
            }

            for item in self._sent_messages[-5:]
        ]

        return analysis

    # --------------------------------------------------------
    # OPTIMIZED DECISION POLICY
    # --------------------------------------------------------

    def _ask(
        self,
        choice,
        state,
        context,
        *,
        counter,
    ):

        if context.game_type != "werewolf":

            return super()._ask(
                choice,
                state,
                context,
                counter=counter,
            )

        self._remember(state)

        parsed = parse_game_state(
            state.raw
        )

        if choice.kind == "message":

            analysis = self._build_analysis(
                state
            )

            inference = analysis.get(
                "inference",
                {},
            )

            required = (
                minimum_messages_required(
                    parsed,
                    inference,
                )
            )

            sent_count = len(
                self._sent_messages
            )

            remaining = choice.prompt.get(
                "remaining_opportunities",
                0,
            )

            seconds_left = state.raw.get(
                "messaging_seconds_left"
            )

            enough_time = (
                not isinstance(
                    seconds_left,
                    (int, float),
                )
                or seconds_left > 15
            )

            discourage_early_end = (
                sent_count < required
                and enough_time
                and remaining > 0
            )

            objective = (
                select_communication_objective(
                    parsed,
                    inference,
                    self._sent_messages,
                )
            )

            original_build = choice.build

            def optimized_build(answer):

                decision = answer.get(
                    "decision"
                )

                if (
                    decision == "end"
                    and discourage_early_end
                ):

                    raise starter.InvalidChoice(
                        "Discussion is still early. "
                        "Make another distinct, "
                        "strategically useful "
                        "contribution."
                    )

                # Apply inherited recipient and
                # message validation first.
                value = original_build(answer)

                if value is (
                    starter.TERMINATE_MESSAGING
                ):

                    return value

                recipients = list(
                    value.recipients or []
                )

                for previous in (
                    self._sent_messages
                ):

                    if previous[
                        "recipients"
                    ] != recipients:

                        continue

                    similarity = (
                        message_similarity(
                            previous["content"],
                            value.content,
                        )
                    )

                    if similarity >= (
                        SIMILARITY_THRESHOLD
                    ):

                        raise starter.InvalidChoice(
                            "This message is too "
                            "similar to your earlier "
                            "message. Make a new "
                            "contribution or end "
                            "when appropriate."
                        )

                return value

            choice = starter.Choice(
                kind=choice.kind,

                prompt={
                    **choice.prompt,

                    "optimized_communication": {
                        "messages_sent": (
                            sent_count
                        ),

                        "minimum_target": required,

                        "early_end_discouraged": (
                            discourage_early_end
                        ),

                        "current_objective": (
                            objective
                        ),

                        "instruction": (
                            "Follow the communication "
                            "objective without inventing "
                            "evidence. Make every "
                            "message distinct."
                        ),
                    },
                },

                schema=choice.schema,

                build=optimized_build,

                fallback=choice.fallback,
            )

        value, answer = super()._ask(
            choice,
            state,
            context,
            counter=counter,
        )

        # Local diagnostic logging.
        # Public reasoning summaries remain neutral.
        if (
            choice.kind == "choose_action"
            and isinstance(answer, dict)
            and value is not None
        ):

            action_id = answer.get(
                "action_id"
            )

            action_label = getattr(
                value,
                "label",
                None,
            )

            self._log(
                "[werewolf-optimized] "
                f"Role={parsed['own_role']} "
                f"Day={parsed['day']} "
                f"Phase={parsed['phase']} "
                f"ActionID={action_id} "
                f"Action={action_label}"
            )

        return value, answer


# ============================================================
# ENTRY POINT
# ============================================================

def create_agent():

    load_dotenv()

    strategy = (
        WEREWOLF_STRATEGY
        + "\n\n"
        + ADVANCED_STRATEGY
        + "\n\n"
        + OPTIMIZED_STRATEGY
    )

    provider = StrategyProvider(
        provider_from_env(),
        strategy,
    )

    return WerewolfOptimizedAgent(
        provider
    )
