"""Werewolf V5.2: evidence-aware village strategy.

Wolf behavior inherits the original V5.1 implementation.
Village-aligned roles receive additional evidence guidance.
"""

from __future__ import annotations

from dotenv import load_dotenv

from examples.llm.providers import provider_from_env

from examples.werewolf_llm_agent import (
    StrategyProvider,
)

from examples.werewolf_v51_agent import (
    WerewolfV51Agent,
    V51_STRATEGY,
)

from examples.llm.werewolf_inference import (
    parse_game_state,
)

from examples.llm.werewolf_village_evidence import (
    assess_village_evidence,
)

from examples.llm.werewolf_village_policy import (
    VILLAGE_GUIDANCE,
    build_village_policy,
)


from examples.llm.werewolf_village_compact import compact_village_evidence


class WerewolfV52Agent(WerewolfV51Agent):

    def _build_analysis(self, state):

        original = super()._build_analysis(state)

        parsed = parse_game_state(state.raw)

        role = parsed["own_role"]

        # Preserve original V5.1 wolf context.
        if role not in {"villager", "seer"}:

            return original

        try:

            result = dict(original)

            result["village_strategy"] = (
                VILLAGE_GUIDANCE
            )

            v5 = result.get("v5_analysis", {})

            joint = v5.get(
                "joint_inference", {}
            )

            # Avoid assuming compact table fields
            # exist if V5.1 compression failed.
            if (
                not v5.get("available")
                or "role_probabilities" not in joint
            ):

                return result

            evidence = assess_village_evidence(
                parsed,
                result,
            )

            result["village_evidence"] = compact_village_evidence(evidence)

            if state.raw.get("phase") == "messaging":

                result["stage_policy"] = (
                    build_village_policy(
                        parsed,
                        evidence,
                        result.get("stage_policy", {}),
                    )
                )

            self._log(
                "[werewolf-v52] "
                f"Role={role} "
                f"Day={parsed['day']} "
                f"WeakEvidence="
                f"{evidence['weak_vote_evidence']} "
                f"NearUniform="
                f"{evidence['near_uniform_suspicion']} "
                f"VerifiedWolves="
                f"{evidence['verified_living_wolves']} "
                f"SeerClaimants="
                f"{evidence['plausible_seer_claimants']}"
            )

            policy = result.get(
                "stage_policy", {}
            )

            if policy:

                self._log(
                    "[werewolf-v52] "
                    f"Stage={policy['stage']} "
                    f"Opportunity="
                    f"{policy.get('opportunity')}"
                )

            return result

        except Exception as exc:

            self._log(
                "[werewolf-v52] "
                f"Village analysis error: {exc}"
            )

            return original


def create_agent():

    load_dotenv()

    provider = StrategyProvider(
        provider_from_env(),
        V51_STRATEGY,
    )

    return WerewolfV52Agent(provider)
