"""Overlapping thematic clues. Associations are author data, never a player glossary."""

from random import Random

NAME_ASSOCIATIONS: dict[str, frozenset[str]] = {
    "The Twins": frozenset(("count", "neighbors", "balance")),
    "The Echo": frozenset(("count", "fragment", "mirror")),
    "The Mirror": frozenset(("mirror", "first", "last")),
    "The Scales": frozenset(("balance", "weight", "vowels")),
    "The Gatekeeper": frozenset(("length", "first", "fragment")),
    "The Ferryman": frozenset(("last", "length", "rhythm")),
    "The Chorus": frozenset(("vowels", "count", "distinct")),
    "The Collector": frozenset(("distinct", "count", "fragment")),
    "The Weaver": frozenset(("fragment", "neighbors", "mirror")),
    "The Drummer": frozenset(("rhythm", "neighbors", "length")),
    "The Measure": frozenset(("weight", "length", "count")),
    "The Watcher": frozenset(("first", "last", "fragment")),
    "The Caravan": frozenset(("length", "neighbors", "distinct")),
    "The Counter": frozenset(("count", "vowels", "weight")),
    "The Circle": frozenset(("mirror", "rhythm", "last")),
    "The Thread": frozenset(("fragment", "first", "last")),
}


def match_names(families: tuple[str, ...], names: tuple[str, ...]) -> tuple[str, ...] | None:
    """Find a one-to-one compatible assignment using augmenting paths.

    The returned mapping is only a generation/validation certificate. It is not
    a uniquely correct answer, a player action, or part of scoring.
    """
    assigned: dict[str, int] = {}

    def assign(index: int, visited: set[str]) -> bool:
        for name in names:
            if name in visited or families[index] not in NAME_ASSOCIATIONS.get(name, ()):
                continue
            visited.add(name)
            if name not in assigned or assign(assigned[name], visited):
                assigned[name] = index
                return True
        return False

    if not all(assign(index, set()) for index in range(len(families))):
        return None
    by_index = {index: name for name, index in assigned.items()}
    return tuple(by_index[index] for index in range(len(families)))


def generate_names(families: tuple[str, ...], seed: int | str) -> tuple[str, ...]:
    rng = Random(f"sphinx-names-v1:{seed}")
    choices = list(NAME_ASSOCIATIONS)
    rng.shuffle(choices)
    matched = match_names(families, tuple(choices))
    if matched is None:
        raise ValueError(
            "no compatible distinct name pool; add overlapping name associations for these families"
        )
    pool = list(matched)
    rng.shuffle(pool)
    return tuple(pool)
