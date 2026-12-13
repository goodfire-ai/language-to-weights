"""Select positive examples by ambiguity among the public predicate vocabulary."""

from functools import lru_cache
from itertools import product
from random import Random
from typing import Literal

from sphinx_council.constraints import ALPHABET, MAX_LENGTH, REGISTRY, Family, Rule

Difficulty = Literal["easy", "hard"]


@lru_cache(maxsize=1)
def candidate_strings() -> tuple[str, ...]:
    """Bounded, diverse search pool; not an enumeration of the answer domain."""
    rng = Random("sphinx-example-pool-v1")
    pool = {"".join(chars) for size in (1, 2, 3) for chars in product(ALPHABET, repeat=size)}
    for a, b in product(ALPHABET, repeat=2):
        for length in range(1, MAX_LENGTH + 1):
            for split in range(length + 1):
                pool.add(a * split + b * (length - split))
            pool.add((a + b) * (length // 2) + a * (length % 2))
    for _ in range(1024):
        size = rng.randint(1, MAX_LENGTH)
        word = "".join(rng.choices(ALPHABET, k=size))
        pool.add(word)
        pool.add(word[: (size + 1) // 2] + word[: size // 2][::-1])
    return tuple(sorted(pool))


@lru_cache(maxsize=16384)
def profile(answer: str, families: tuple[Family, ...]) -> tuple:
    return tuple(
        family.measure(answer, parameter) for family in families for parameter in family.parameters
    )


def ambiguity(
    examples: tuple[str, ...], families: tuple[Family, ...] | None = None
) -> tuple[int, int]:
    """Number of surviving families and parameterized rules, not information bits.

    For a given family/parameter, equal measured values on every example define
    exactly one consistent rule. Logically equivalent rules are counted separately.
    """
    if not examples:
        raise ValueError("ambiguity requires at least one example")
    families = tuple(REGISTRY.values()) if families is None else families
    owners = [family.name for family in families for _ in family.parameters]
    common = [
        owner
        for owner, values in zip(
            owners, zip(*(profile(s, families) for s in examples), strict=True), strict=True
        )
        if len(set(values)) == 1
    ]
    return len(set(common)), len(common)


def select_examples(
    rule: Rule, council: tuple[Rule, ...], witness: str, seed: str, difficulty: Difficulty
) -> tuple[str, ...]:
    if difficulty not in ("easy", "hard"):
        raise ValueError("difficulty must be easy or hard")
    # Mutations supply examples for rare rules that uniform sampling misses.
    pool = set(candidate_strings())
    pool.add(witness)
    for index in range(len(witness)):
        for letter in ALPHABET:
            pool.add(witness[:index] + letter + witness[index + 1 :])
    accepted = sorted(s for s in pool if rule.accepts(s))
    # Avoid handing out a council solution when the sampled pool offers alternatives.
    partial = [s for s in accepted if not all(other.accepts(s) for other in council)]
    candidates = partial or accepted
    rng = Random(f"sphinx-examples-v1:{seed}")
    count = min(3, len(candidates))
    # Easy and hard select from the SAME bank, so their ambiguity ordering is exact.
    bank = [tuple(rng.sample(candidates, count)) for _ in range(128)]
    families = tuple(REGISTRY.values())
    choose = min if difficulty == "easy" else max
    return choose(bank, key=lambda examples: ambiguity(examples, families))


def vocabulary() -> str:
    return "POSSIBLE RULES (not assigned to any sphinx):\n" + "\n".join(
        f"- {family.vocabulary}" for family in REGISTRY.values()
    )
