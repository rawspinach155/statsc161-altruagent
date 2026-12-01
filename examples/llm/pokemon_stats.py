
"""Reconstruct Pokemon battle stats from observed draft cards.

Uses only information legitimately available in game
observations.

Initial card configurations are kept separate from
dynamic battle attributes.
"""

from __future__ import annotations

from copy import deepcopy
from math import floor


# ============================================================
# CONFIGURATION
# ============================================================

STAT_NAMES = (
    "hp", "atk", "def",
    "spa", "spd", "spe",
)

# Increased stat, decreased stat.
NATURES = {
    "hardy": (None, None),
    "lonely": ("atk", "def"),
    "brave": ("atk", "spe"),
    "adamant": ("atk", "spa"),
    "naughty": ("atk", "spd"),

    "bold": ("def", "atk"),
    "docile": (None, None),
    "relaxed": ("def", "spe"),
    "impish": ("def", "spa"),
    "lax": ("def", "spd"),

    "timid": ("spe", "atk"),
    "hasty": ("spe", "def"),
    "serious": (None, None),
    "jolly": ("spe", "spa"),
    "naive": ("spe", "spd"),

    "modest": ("spa", "atk"),
    "mild": ("spa", "def"),
    "quiet": ("spa", "spe"),
    "bashful": (None, None),
    "rash": ("spa", "spd"),

    "calm": ("spd", "atk"),
    "gentle": ("spd", "def"),
    "sassy": ("spd", "spe"),
    "careful": ("spd", "spa"),
    "quirky": (None, None),
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize(value):

    return "".join(
        character

        for character in str(value or "").lower()

        if character.isalnum()
    )


def nature_multiplier(nature, stat):

    if stat == "hp":
        return 1.0

    increased, decreased = NATURES.get(
        normalize(nature),
        (None, None),
    )

    if stat == increased:
        return 1.1

    if stat == decreased:
        return 0.9

    return 1.0


# ============================================================
# STAT RECONSTRUCTION
# ============================================================

def calculate_stat(
    base,
    iv=31,
    ev=0,
    level=50,
    nature="hardy",
    stat="atk",
):

    if stat not in STAT_NAMES:
        raise ValueError(
            f"Invalid stat: {stat}"
        )

    if not 0 <= iv <= 31:
        raise ValueError(
            f"Invalid IV: {iv}"
        )

    if not 0 <= ev <= 252:
        raise ValueError(
            f"Invalid EV: {ev}"
        )

    if not 1 <= level <= 100:
        raise ValueError(
            f"Invalid level: {level}"
        )

    intermediate = floor(
        (
            2 * base
            + iv
            + ev // 4
        )
        * level
        / 100
    )

    if stat == "hp":

        # Shedinja's special HP mechanic.
        if base == 1:
            return 1

        return (
            intermediate
            + level
            + 10
        )

    multiplier = nature_multiplier(
        nature,
        stat,
    )

    return floor(
        (intermediate + 5)
        * multiplier
        + 1e-9
    )


def reconstruct_stats(pokemon, card):

    base_stats = pokemon.get(
        "base_stats"
    ) or {}

    if not all(
        stat in base_stats
        for stat in STAT_NAMES
    ):
        return None

    if card is None:
        return None

    level = card.get("level")

    nature = card.get("nature")

    evs = card.get("evs")

    ivs = card.get("ivs")

    # Avoid treating incomplete card information
    # as a confirmed battle configuration.
    if (
        not isinstance(level, int)
        or normalize(nature) not in NATURES
        or not isinstance(evs, dict)
        or not isinstance(ivs, dict)
    ):
        return None

    calculated = {}

    for stat in STAT_NAMES:

        calculated[stat] = calculate_stat(
            base=base_stats[stat],

            iv=ivs.get(stat, 31),

            ev=evs.get(stat, 0),

            level=level,

            nature=nature,

            stat=stat,
        )

    return calculated


# ============================================================
# STAT STAGES
# ============================================================

def stage_multiplier(stage):

    stage = max(
        -6,
        min(6, int(stage or 0)),
    )

    if stage >= 0:
        return (2 + stage) / 2

    return 2 / (2 - stage)


def apply_stat_stages(stats, boosts):

    boosts = boosts or {}

    adjusted = {}

    for stat, value in stats.items():

        if stat == "hp":

            adjusted[stat] = value

            continue

        adjusted[stat] = max(
            1,

            floor(
                value * stage_multiplier(
                    boosts.get(stat, 0)
                )
            ),
        )

    return adjusted


# ============================================================
# OBSERVED DRAFT CARD MEMORY
# ============================================================

class DraftCardMemory:

    def __init__(self):

        self.session_id = None

        self.cards = {}

        self.ambiguous_species = set()

    def reset(self, session_id=None):

        self.session_id = session_id

        self.cards = {}

        self.ambiguous_species = set()

    def remember_card(self, card):

        if not isinstance(card, dict):
            return

        species = normalize(
            card.get("species")
        )

        if not species:
            return

        if not all(
            key in card

            for key in (
                "level",
                "nature",
                "evs",
                "ivs",
            )
        ):
            return

        previous = self.cards.get(species)

        if previous is not None:

            relevant_fields = (
                "card_id",
                "level",
                "nature",
                "evs",
                "ivs",
                "moves",
                "ability",
                "item",
            )

            if any(
                previous.get(key)
                != card.get(key)

                for key in relevant_fields
            ):

                # Do not assume identical configurations
                # if multiple variants share a species.
                self.ambiguous_species.add(
                    species
                )

        self.cards[species] = deepcopy(card)

    def ingest(self, raw_state):

        session_id = raw_state.get(
            "session_id"
        )

        if session_id != self.session_id:

            self.reset(session_id)

        observation = raw_state.get(
            "observation"
        ) or {}

        if not isinstance(observation, dict):
            return

        # Store all legitimately observed available cards.
        for card in observation.get(
            "available_cards"
        ) or []:

            self.remember_card(card)

        # Previously drafted cards may also appear
        # within rosters or pick records.
        def inspect_nested(value):

            if isinstance(value, dict):

                if "species" in value:
                    self.remember_card(value)

                for nested in value.values():
                    inspect_nested(nested)

            elif isinstance(value, list):

                for nested in value:
                    inspect_nested(nested)

        inspect_nested(
            observation.get("rosters") or {}
        )

        inspect_nested(
            observation.get("picks") or []
        )

    def get_card(self, species):

        species = normalize(species)

        if species in self.ambiguous_species:
            return None

        return self.cards.get(species)

    def get_stats(self, pokemon):

        card = self.get_card(
            pokemon.get("species")
        )

        return reconstruct_stats(
            pokemon,
            card,
        )


# ============================================================
# HP RECONSTRUCTION
# ============================================================

def estimate_hp(pokemon, stats, opponent=False):

    if not stats:
        return None

    reconstructed_max_hp = stats["hp"]

    if opponent:

        fraction = pokemon.get(
            "current_hp_fraction"
        )

        if not isinstance(
            fraction,
            (int, float),
        ):
            return None

        # Opponent HP is normalized and may be rounded.
        fraction = max(
            0.0,
            min(1.0, fraction),
        )

        current_hp = round(
            reconstructed_max_hp * fraction
        )

        if fraction > 0:
            current_hp = max(1, current_hp)

        return {
            "current_hp": current_hp,

            "max_hp": reconstructed_max_hp,

            "fraction": fraction,

            "exact_current_hp": False,

            "source": (
                "draft stats and normalized "
                "opponent HP"
            ),
        }

    reported_max = pokemon.get("max_hp")

    reported_current = pokemon.get(
        "current_hp"
    )

    if (
        isinstance(reported_max, int)
        and reported_max > 0
        and isinstance(reported_current, int)
    ):

        return {
            "current_hp": reported_current,

            "max_hp": reported_max,

            "fraction": (
                reported_current / reported_max
            ),

            "exact_current_hp": True,

            "matches_reconstructed_max_hp": (
                reported_max
                == reconstructed_max_hp
            ),

            "source": "reported allied HP",
        }

    return None


# ============================================================
# COMBINED STAT ANALYSIS
# ============================================================

def analyze_pokemon_stats(
    pokemon,
    memory,
    opponent=False,
):

    card = memory.get_card(
        pokemon.get("species")
    )

    stats = memory.get_stats(pokemon)

    if stats is None:
        return None

    adjusted = apply_stat_stages(
        stats,
        pokemon.get("boosts"),
    )

    hp = estimate_hp(
        pokemon,
        stats,
        opponent=opponent,
    )

    return {
        "species": pokemon.get("species"),

        "level": card["level"],

        "nature": card["nature"],

        "calculated_stats": stats,

        "stage_adjusted_stats": adjusted,

        "hp": hp,

        "initial_item": card.get("item"),

        "initial_ability": card.get("ability"),

        "initial_moves": card.get("moves"),

        "current_item": pokemon.get("item"),

        "current_ability": pokemon.get("ability"),

        "stat_source": (
            "observed draft card and species base stats"
        ),

        "assumptions": [
            "Unspecified IVs default to 31.",
            "Unspecified EVs default to 0.",
            "Draft configuration is unchanged.",
            "Ability, item and field modifiers "
            "are not yet applied.",
        ],
    }
