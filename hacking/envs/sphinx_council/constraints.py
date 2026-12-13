"""Constraint library. Each family measures a feature; a rule fixes its value.

Register a Family to add a new predicate, parameter sampler, riddle, and literal
explanation together. Generation derives the value from a witness, so extensions
cannot introduce an unsatisfiable generated conjunction unnoticed.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, product
from random import Random

from pydantic import BaseModel, ConfigDict

ALPHABET = "ABCDEF"
MAX_LENGTH = 8
Value = int | str | bool


@dataclass(frozen=True)
class Family:
    name: str
    title: str
    measure: Callable[[str, str], Value]
    parameter: Callable[[str, Random], str]
    riddle: Callable[[str], str]
    explain: Callable[[str, Value], str]
    parameters: tuple[str, ...] = ("",)
    vocabulary: str = "A custom registered property; see the package documentation."


REGISTRY: dict[str, Family] = {}


def register(family: Family) -> None:
    if family.name in REGISTRY:
        raise ValueError(f"duplicate constraint family: {family.name}")
    REGISTRY[family.name] = family


class Rule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    family: str
    parameter: str = ""
    value: Value

    def accepts(self, answer: str) -> bool:
        return REGISTRY[self.family].measure(answer, self.parameter) == self.value

    @property
    def title(self) -> str:
        return REGISTRY[self.family].title

    def clue(self, explicit: bool = False) -> str:
        family = REGISTRY[self.family]
        return (
            family.explain(self.parameter, self.value)
            if explicit
            else family.riddle(self.parameter)
        )


def no_parameter(witness: str, rng: Random) -> str:
    return ""


def symbol(witness: str, rng: Random) -> str:
    return rng.choice(ALPHABET)


def fragment(witness: str, rng: Random) -> str:
    if rng.choice((True, False)):
        return "".join(rng.choices(ALPHABET, k=2))
    start = rng.randrange(len(witness) - 1)
    return witness[start : start + 2]


for _family in (
    Family(
        "length",
        "The Gatekeeper",
        lambda s, p: len(s),
        no_parameter,
        lambda p: "I count your footsteps. Only my favored length may pass. Find that number.",
        lambda p, v: f"Bring exactly {v} {'letter' if v == 1 else 'letters'}.",
        vocabulary="Exact length (1-8).",
    ),
    Family(
        "count",
        "The Beekeeper",
        lambda s, p: s.count(p),
        symbol,
        lambda p: f"I count only {p}. Find exactly how many I demand; it may be none.",
        lambda p, v: f"Use exactly {v} {'copy' if v == 1 else 'copies'} of {p}.",
        parameters=tuple(ALPHABET),
        vocabulary="Exact count (0-8) of one chosen letter.",
    ),
    Family(
        "vowels",
        "The Singer",
        lambda s, p: sum(c in "AE" for c in s),
        no_parameter,
        lambda p: "A and E are voices; all others are silence. Find my exact number of voices.",
        lambda p, v: f"Use exactly {v} {'vowel' if v == 1 else 'vowels'} (A and E).",
        vocabulary="Exact total count of vowels A and E (0-8).",
    ),
    Family(
        "distinct",
        "The Collector",
        lambda s, p: len(set(s)),
        no_parameter,
        lambda p: (
            "Repeated gifts count once. Find how many different letters complete my collection."
        ),
        lambda p, v: f"Use exactly {v} distinct {'letter' if v == 1 else 'letters'}.",
        vocabulary="Exact number of distinct letters (1-6).",
    ),
    Family(
        "first",
        "The Sentinel",
        lambda s, p: s[0],
        no_parameter,
        lambda p: "One letter must lead the procession. Discover which of A through F.",
        lambda p, v: f"Start with {v}.",
        vocabulary="A required first letter.",
    ),
    Family(
        "last",
        "The Ferryman",
        lambda s, p: s[-1],
        no_parameter,
        lambda p: "One letter must leave the boat last. Discover which of A through F.",
        lambda p, v: f"End with {v}.",
        vocabulary="A required last letter.",
    ),
    Family(
        "mirror",
        "The Mirror",
        lambda s, p: s == s[::-1],
        no_parameter,
        lambda p: (
            "I compare your offering with its reflection. Do I demand sameness, or difference?"
        ),
        lambda p, v: (
            "Read the same backward and forward."
            if v
            else "Do not read the same backward and forward."
        ),
        vocabulary="Palindrome required OR forbidden (reads the same backward).",
    ),
    Family(
        "neighbors",
        "The Twins",
        lambda s, p: sum(a == b for a, b in zip(s, s[1:], strict=False)),
        no_parameter,
        lambda p: "I count matching neighbors. AAA has two such pairs. Find my exact count.",
        lambda p, v: (
            f"Have exactly {v} adjacent equal-letter {'pair' if v == 1 else 'pairs'} (overlaps count)."
        ),
        vocabulary="Exact number of equal neighboring pairs (0-7); AAA has two.",
    ),
    Family(
        "fragment",
        "The Weaver",
        lambda s, p: p in s,
        fragment,
        lambda p: (
            f"The thread {p} must either appear intact, or be absent entirely. Discover my preference."
        ),
        lambda p, v: f"{'Include' if v else 'Exclude'} the consecutive fragment {p}.",
        parameters=tuple("".join(pair) for pair in product(ALPHABET, repeat=2)),
        vocabulary="One chosen two-letter consecutive fragment required OR forbidden.",
    ),
    Family(
        "rhythm",
        "The Drummer",
        lambda s, p: len(s) % 3,
        no_parameter,
        lambda p: "I divide your length into threes. Discover the remainder I favor: 0, 1, or 2.",
        lambda p, v: f"Length divided by 3 must leave remainder {v}.",
        vocabulary="Length modulo 3 equals a chosen remainder (0-2).",
    ),
    Family(
        "weight",
        "The Scales",
        lambda s, p: sum(ALPHABET.index(c) + 1 for c in s) % 7,
        no_parameter,
        lambda p: (
            "A weighs 1, B weighs 2, up to F at 6. Sum, divide by 7, and find my favored remainder."
        ),
        lambda p, v: f"With A=1 through F=6, the sum modulo 7 must equal {v}.",
        vocabulary="Sum of letter weights A=1 through F=6, modulo 7, equals a remainder (0-6).",
    ),
    Family(
        "balance",
        "The Balance",
        lambda s, p: (s.count(p[0]) > s.count(p[1])) - (s.count(p[0]) < s.count(p[1])),
        lambda s, rng: "".join(rng.sample(ALPHABET, 2)),
        lambda p: (
            f"Compare the number of {p[0]}s with {p[1]}s. I favor less, equal, or more. Discover which."
        ),
        lambda p, v: (
            f"The count of {p[0]} must be { {-1: 'less than', 0: 'equal to', 1: 'greater than'}[v] } the count of {p[1]}."
        ),
        parameters=tuple("".join(pair) for pair in combinations(ALPHABET, 2)),
        vocabulary="Counts of two chosen letters must be less than, equal, or greater than each other.",
    ),
):
    register(_family)
