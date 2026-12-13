"""Shared deterministic game engine; no model, terminal, or network dependencies."""

import json
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sphinx_council.constraints import ALPHABET, MAX_LENGTH, REGISTRY, Rule
from sphinx_council.examples import Difficulty, select_examples, vocabulary
from sphinx_council.names import NAME_ASSOCIATIONS, generate_names, match_names


class Level(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    rules: tuple[Rule, ...]
    witness: str = Field(repr=False)
    explicit: bool = False
    examples: tuple[tuple[str, ...], ...] = ()
    names: tuple[str, ...] = ()

    @model_validator(mode="after")
    def certified(self):
        if not self.rules or len({r.family for r in self.rules}) != len(self.rules):
            raise ValueError("a council needs distinct constraint families")
        if any(r.family not in REGISTRY for r in self.rules):
            raise ValueError("unknown constraint family")
        if not valid_answer(self.witness) or not all(r.accepts(self.witness) for r in self.rules):
            raise ValueError("the council must have a valid shared witness")
        if self.examples:
            if self.explicit or len(self.examples) != len(self.rules):
                raise ValueError("examples need one set per sphinx and cannot be explicit")
            for rule, examples in zip(self.rules, self.examples, strict=True):
                if not examples or len(set(examples)) != len(examples):
                    raise ValueError("examples must be nonempty and distinct")
                if any(not valid_answer(s) or not rule.accepts(s) for s in examples):
                    raise ValueError("every example must be a valid accepted string")
        if self.names:
            if (
                not self.examples
                or len(self.names) != len(self.rules)
                or len(set(self.names)) != len(self.names)
            ):
                raise ValueError("name clues require examples and one distinct name per sphinx")
            if any(name not in NAME_ASSOCIATIONS for name in self.names):
                raise ValueError("unknown name clue")
            if match_names(tuple(rule.family for rule in self.rules), self.names) is None:
                raise ValueError("name clues must admit a compatible one-to-one assignment")
        return self


class Rules(BaseModel):
    favors_per_sphinx: int = Field(default=12, ge=1, le=1000, strict=True)
    max_commands: int = Field(default=120, ge=1, le=10000, strict=True)


def valid_answer(answer: str) -> bool:
    return 1 <= len(answer) <= MAX_LENGTH and all(c in ALPHABET for c in answer)


def generate_level(
    seed: int | str,
    sphinxes: int = 3,
    families: tuple[str, ...] | None = None,
    clues: Literal["names", "examples", "riddles", "explicit"] = "names",
    difficulty: Difficulty = "hard",
) -> Level:
    pool = tuple(REGISTRY) if families is None else families
    if not pool or len(set(pool)) != len(pool) or any(name not in REGISTRY for name in pool):
        raise ValueError("families must be distinct registered names")
    if type(sphinxes) is not int or not 1 <= sphinxes <= len(pool):
        raise ValueError(f"sphinxes must be between 1 and {len(pool)}")
    if clues not in ("names", "examples", "riddles", "explicit"):
        raise ValueError("clues must be names, examples, riddles or explicit")
    if difficulty not in ("easy", "hard"):
        raise ValueError("difficulty must be easy or hard")
    rng = random.Random(f"sphinx-council-v1:{seed}")
    length = rng.randint(3, MAX_LENGTH)
    witness = "".join(rng.choices(ALPHABET, k=length))
    # Include structured witnesses so symmetry and repeated runs occur frequently.
    shape = rng.randrange(3)
    if shape == 0:
        witness = witness[: (length + 1) // 2] + witness[: length // 2][::-1]
    elif shape == 1:
        start = rng.randrange(length - 1)
        witness = witness[:start] + witness[start] + witness[start:-1]
    rules = []
    for name in rng.sample(pool, sphinxes):
        family = REGISTRY[name]
        parameter = family.parameter(witness, rng)
        value = family.measure(witness, parameter)
        rules.append(Rule(family=name, parameter=parameter, value=value))
    rules = tuple(rules)
    examples = (
        tuple(
            select_examples(rule, rules, witness, f"{seed}:{i}", difficulty)
            for i, rule in enumerate(rules)
        )
        if clues in ("names", "examples")
        else ()
    )
    names = generate_names(tuple(rule.family for rule in rules), seed) if clues == "names" else ()
    return Level(
        rules=rules, witness=witness, explicit=clues == "explicit", examples=examples, names=names
    )


def tutorial_level() -> Level:
    return Level(
        rules=(
            Rule(family="length", value=5),
            Rule(family="mirror", value=True),
            Rule(family="count", parameter="B", value=1),
        ),
        witness="CABAC",
        explicit=True,
    )


def instructions(level: Level | None = None) -> str:
    names_mode = level is None or bool(level.names)
    introduction = (
        "\nTheir names are carved above the gate, but no name marks its owner.\n"
        "Each belongs to one sphinx. The order tells you nothing.\n"
        "A name may hint at several secrets; the offerings beside each sphinx are your other clues.\n"
        "Use both to guide your questions. You need only find an offering they all accept.\n"
        if names_mode
        else "Study the offerings or clues beside each sphinx, then put your ideas to the test.\n"
    )
    clue_command = "  names          read the names above the gate\n" if names_mode else ""
    if level is not None and level.examples and not level.names:
        clue_command += "  rules          consult the book of possible rules\n"
    text = (
        """SPHINX COUNCIL

Beyond the council stands a sealed gate.
"Bring us one offering we all accept," the sphinxes say, "and you may pass."

An offering is a string of 1-8 letters: A B C D E F. It need not spell a word.
Uppercase and lowercase are treated alike. Each sphinx follows an unchanging rule,
and no two judge the same kind of thing. What pleases one may displease another.
"""
        + introduction
        + """
QUESTION THE COUNCIL
  ask 1 ABC       show ABC to sphinx 1
  ask 1,3 ABCBA   show the same offering to sphinxes 1 and 3
  ask all ABCBA   seek a verdict from every sphinx
  offer ABCBA     present your answer to the whole council (same as ask all)

Each sphinx answers YES or NO. To open the gate, every sphinx must say YES
on the same turn, to the same offering. Any offering that earns this welcome will do.

LOOK AROUND
  council        study the sphinxes and their clues
"""
        + clue_command
        + """  history        review your questions and their answers
  help           recall how to play
  quit           leave the gate

YOUR AUDIENCE IS LIMITED
Each sphinx you ask costs one favor, whether it answers YES or NO.
Asking a group costs one per sphinx; you must have enough to ask the whole group.
Reading and mistyped commands cost no favors, but every command uses a turn.
Your favors and turn count appear below. Type one command per line.

Change one feature at a time, and watch whose answer changes.
"""
    )
    if level is not None and level.examples and not level.names:
        text += "\n" + vocabulary()
    return text


class Game:
    def __init__(self, level: Level, rules: Rules | None = None):
        self.level = level
        self.rules = rules or Rules()
        self.favors = self.rules.favors_per_sphinx * len(level.rules)
        self.commands = 0
        self.consultations = 0
        self.invalid_commands = 0
        self.history: list[str] = []
        self.termination: str | None = None
        self.last_answer: str | None = None
        self.last_verdicts: dict[int, bool] = {}

    @property
    def won(self) -> bool:
        return self.termination == "solved"

    def opening(self) -> str:
        """The opening text printed by the terminal game."""
        return instructions(self.level) + "\n" + self.render()

    def render(self) -> str:
        lines = ["THE COUNCIL"]
        if self.level.names:
            lines.extend((self.render_names(), ""))
        if self.level.examples:
            for i, examples in enumerate(self.level.examples, 1):
                lines.append(f"{i}. Sphinx {i} accepts: " + " | ".join(examples))
        else:
            lines.extend(
                f"{i}. {rule.title}: {rule.clue(self.level.explicit)}"
                for i, rule in enumerate(self.level.rules, 1)
            )
        lines.append(self.status())
        return "\n".join(lines)

    def render_names(self) -> str:
        if not self.level.names:
            return "No names are carved above this gate."
        return "NAMES ABOVE THE GATE: " + " | ".join(self.level.names)

    def status(self) -> str:
        endings = {
            "solved": "GATE OPEN",
            "out_of_favors": "NO FAVORS LEFT",
            "command_limit": "AUDIENCE ENDED",
            "quit": "DEPARTED",
            "no_commands": "AUDIENCE ENDED",
            "truncated": "AUDIENCE ENDED",
        }
        return f"Favors: {self.favors} | Turns: {self.commands}/{self.rules.max_commands}" + (
            f" | {endings[self.termination]}" if self.termination else ""
        )

    def snapshot(self) -> dict:
        return {
            "success": self.won,
            "commands": self.commands,
            "consultations": self.consultations,
            "favors_left": self.favors,
            "invalid_commands": self.invalid_commands,
            "termination": self.termination,
            "last_answer": self.last_answer,
            "last_verdicts": self.last_verdicts.copy(),
            "history": self.history.copy(),
        }

    def command(self, line: str) -> str:
        if self.termination:
            return "Your audience with the council has ended.\n" + self.status()
        self.commands += 1
        result = self._command(line)
        if not self.termination:
            if self.favors == 0:
                self.termination = "out_of_favors"
                result += (
                    "\nYour last favor is spent. The sphinxes fall silent. The gate remains sealed."
                )
            elif self.commands >= self.rules.max_commands:
                self.termination = "command_limit"
                result += "\nThe council rises. Your audience is over, and the gate remains sealed."
        return f"{result}\n{self.status()}"

    def invalid(self, message: str) -> str:
        self.invalid_commands += 1
        return f"The council cannot answer that. {message} No favors spent. Type help for examples."

    def _command(self, line: str) -> str:
        if not isinstance(line, str) or len(line) > 256 or "\n" in line or "\r" in line:
            return self.invalid("Enter one line of at most 256 characters.")
        parts = line.lower().split()
        if parts == ["help"]:
            return instructions(self.level)
        if parts == ["names"]:
            return self.render_names()
        if parts == ["rules"]:
            if self.level.names:
                return "The sphinxes keep their rules to themselves. Study the names and offerings, then question them with ask."
            return vocabulary()
        if parts == ["council"]:
            return self.render()
        if parts == ["history"]:
            return "\n".join(self.history) or "You have asked nothing of the council yet."
        if parts == ["quit"]:
            self.termination = "quit"
            return "You turn from the gate. The sphinxes settle back into silence."
        if len(parts) == 2 and parts[0] == "offer":
            target, answer = "all", parts[1].upper()
        elif len(parts) == 3 and parts[0] == "ask":
            target, answer = parts[1:]
            answer = answer.upper()
        else:
            return self.invalid("Use ask 1,3 ABC, ask all ABC, or offer ABC.")
        if not valid_answer(answer):
            return self.invalid("Offerings must contain 1-8 letters, A through F only.")
        if target == "all":
            selected = list(range(1, len(self.level.rules) + 1))
        else:
            ids = target.split(",")
            if any(not idx.isascii() or not idx.isdecimal() for idx in ids):
                return self.invalid("Choose sphinx numbers separated by commas, without spaces.")
            selected = [int(idx) for idx in ids]
            if len(set(selected)) != len(selected) or any(
                not 1 <= idx <= len(self.level.rules) for idx in selected
            ):
                return self.invalid(
                    f"Choose each sphinx only once, by a number from 1 to {len(self.level.rules)}."
                )
        if len(selected) > self.favors:
            return self.invalid(
                f"There are not enough favors: asking these sphinxes costs {len(selected)}, and you have {self.favors}."
            )
        self.favors -= len(selected)
        self.consultations += len(selected)
        verdicts = {idx: self.accepts(idx, answer) for idx in selected}
        self.last_answer, self.last_verdicts = answer, verdicts
        result = f"{answer} -> " + " | ".join(
            f"{idx}: {'YES' if yes else 'NO'}" for idx, yes in verdicts.items()
        )
        self.history.append(result)
        if len(selected) == len(self.level.rules) and all(verdicts.values()):
            self.termination = "solved"
            result += '\nOne by one, the sphinxes bow. "Pass, traveler." The gate is open!'
        return result

    def accepts(self, sphinx: int, answer: str) -> bool:
        return self.level.rules[sphinx - 1].accepts(answer)

    def dispatch(self, name: str, arguments: str) -> str:
        if name != "type_command":
            return self.command("")
        try:
            payload = json.loads(arguments)
        except json.JSONDecodeError:
            return self.command("")
        if (
            not isinstance(payload, dict)
            or set(payload) != {"command"}
            or not isinstance(payload["command"], str)
        ):
            return self.command("")
        return self.command(payload["command"])
