"""Isolated V6 vs V7 Pokemon benchmark wrapper.

Testing only. Never use this wrapper in official tournament games.
"""

from __future__ import annotations

import os
import sys
import hashlib
import importlib
import subprocess

from pathlib import Path
from dotenv import load_dotenv


DEVELOPMENT_ROOT = (
    Path(__file__).resolve().parents[1]
)

VERSIONS = {
    "v6": {
        "root": (
            DEVELOPMENT_ROOT.parent
            / "altruagent-v6-frozen"
        ),
        "commit": (
            "b1b76cd326bac7cb19b07f6ca1e6637444c87221"
        ),
        "module": "examples.predictive_agent",
        "class": "PredictiveAgent",
        "damage_hash": "fb84587422bfcc66",
        "moves_hash": "09a0f81933d02885",
    },

    "v7": {
        "root": (
            DEVELOPMENT_ROOT.parent
            / "altruagent-v7-frozen"
        ),
        "commit": (
            "09b3a5d1480968427ea15f8acc043b4a0b6e8103"
        ),
        "module": "examples.tactical_agent",
        "class": "TacticalAgent",
        "damage_hash": "ed9efab96fec3a66",
        "moves_hash": "6dbe2278c5921082",
    },
}


def fingerprint(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()[:16]


def verify_worktree(config):

    root = config["root"].resolve()

    actual = subprocess.check_output(
        [
            "git", "-C", str(root),
            "rev-parse", "HEAD",
        ],
        text=True,
    ).strip()

    if actual != config["commit"]:

        raise RuntimeError(
            f"Unexpected frozen commit: {actual}"
        )

    status = subprocess.check_output(
        [
            "git", "-C", str(root),
            "status", "--short",
        ],
        text=True,
    ).strip()

    if status:

        raise RuntimeError(
            f"Frozen worktree is not clean: {status}"
        )

    return root


def verify_imports(root):

    checked = 0

    for name, module in list(sys.modules.items()):

        if not (
            name == "examples"
            or name.startswith("examples.")
        ):

            continue

        # The benchmark wrapper itself belongs
        # to the development repository.

        if name == __name__:
            continue

        filename = getattr(
            module, "__file__", None
        )

        if filename is None:
            continue

        path = Path(filename).resolve()

        if not path.is_relative_to(root):

            raise RuntimeError(
                f"Source isolation failure: "
                f"{name}: {path}"
            )

        checked += 1

    return checked


def load_frozen_agent(version, seat):

    config = VERSIONS[version]

    root = verify_worktree(config)

    # Refuse to initialize if another frozen agent
    # has already been loaded in this process.

    previous = getattr(
        sys,
        "_pokemon_frozen_benchmark_version",
        None,
    )

    if previous is not None:

        raise RuntimeError(
            "A frozen benchmark agent is already "
            f"loaded in this process: {previous}"
        )

    # Load the shared configuration without
    # copying credentials into either worktree.

    load_dotenv(
        DEVELOPMENT_ROOT / ".env"
    )

    os.environ["POKEMON_CARD_RECOVERY"] = "0"

    # Reject already-imported agent dependencies.
    # Do not silently mix module implementations.

    conflicts = [
        name

        for name in sys.modules

        if name.startswith("examples.")
        and name != __name__
    ]

    if conflicts:

        raise RuntimeError(
            "Unexpected modules imported before "
            f"frozen initialization: {conflicts}"
        )

    # Put the frozen source directory first.

    sys.path.insert(
        0, str(root)
    )

    # The examples namespace may already exist
    # because it contains this benchmark wrapper.
    # Restrict future submodule imports to the
    # selected frozen examples directory.

    examples_package = sys.modules.get(
        "examples"
    )

    if examples_package is not None:

        examples_package.__path__ = [
            str(root / "examples")
        ]

    importlib.invalidate_caches()

    module = importlib.import_module(
        config["module"]
    )

    damage = importlib.import_module(
        "examples.llm.pokemon_damage"
    )

    moves = importlib.import_module(
        "examples.llm.pokemon_moves"
    )

    providers = importlib.import_module(
        "examples.llm.providers"
    )

    if fingerprint(
        damage.__file__
    ) != config["damage_hash"]:

        raise RuntimeError(
            "Damage estimator fingerprint mismatch"
        )

    if fingerprint(
        moves.__file__
    ) != config["moves_hash"]:

        raise RuntimeError(
            "Move database fingerprint mismatch"
        )

    checked = verify_imports(root)

    prefix = (
        f"[{version.upper()} seat={seat}]"
    )

    def log(message):

        print(
            f"{prefix} {message}",
            flush=True,
        )

    # Attribute provider and rate-limiter logs
    # to the correct agent without changing
    # either frozen source tree.

    import builtins

    def tagged_print(*args, **kwargs):

        builtins.print(
            prefix,
            *args,
            **kwargs,
        )

    providers.print = tagged_print

    rate_limiter = importlib.import_module(
        "examples.llm.rate_limiter"
    )

    rate_limiter.print = tagged_print

    agent_class = getattr(
        module, config["class"]
    )

    agent = agent_class(
        providers.provider_from_env(),
        log=log,
    )

    checked = verify_imports(root)

    sys._pokemon_frozen_benchmark_version = (
        version
    )

    print(
        f"[benchmark] Seat {seat}: "
        f"{version.upper()} AGENT "
        f"pid={os.getpid()} "
        f"commit={config['commit'][:7]} "
        f"isolated_modules={checked}",
        flush=True,
    )

    print(
        f"[benchmark] Seat {seat}: "
        f"source={root}",
        flush=True,
    )

    print(
        f"[benchmark] Seat {seat}: "
        f"damage_hash={fingerprint(damage.__file__)} "
        f"moves_hash={fingerprint(moves.__file__)}",
        flush=True,
    )

    return agent


class FrozenBenchmarkAgent:

    def __init__(self):

        self.agent = None

        self.initialized_seat = None

        self.seat_agents = {
            0: os.getenv(
                "BENCHMARK_SEAT_0", "v7"
            ).strip().lower(),

            1: os.getenv(
                "BENCHMARK_SEAT_1", "v6"
            ).strip().lower(),
        }

        if set(
            self.seat_agents.values()
        ) != {"v6", "v7"}:

            raise ValueError(
                "Expected exactly one V6 and "
                "one V7 agent."
            )


    def _initialize(self, context):

        seat = context.seat_position

        if seat not in (0, 1):

            raise ValueError(
                "Expected a two-player match."
            )

        if self.agent is not None:

            if seat != self.initialized_seat:

                raise RuntimeError(
                    "Worker attempted to control "
                    "multiple seats."
                )

            return

        if context.game_type != (
            "pokemon_vgc_doubles_draft"
        ):

            raise RuntimeError(
                "This benchmark only supports "
                "Pokemon VGC doubles draft."
            )

        version = self.seat_agents[seat]

        self.agent = load_frozen_agent(
            version,
            seat,
        )

        self.initialized_seat = seat


    def choose_action(self, state, context):

        self._initialize(context)

        return self.agent.choose_action(
            state,
            context,
        )


    def choose_message(self, state, context):

        self._initialize(context)

        return self.agent.choose_message(
            state,
            context,
        )


    def on_action_result(self, result, context):

        if self.agent is not None:

            handler = getattr(
                self.agent,
                "on_action_result",
                None,
            )

            if handler is not None:

                handler(result, context)


def create_agent():

    return FrozenBenchmarkAgent()
