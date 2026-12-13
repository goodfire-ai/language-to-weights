#!/usr/bin/env python3
"""Skill-family definitions for skill editing (paper Section 4.2:
"Editing insights controls what skills are learned"), plus two helpers.

RULES[task][letter] is the written definition of one family of insights. The task model is given
these definitions together with the 25 insights of a bank and assigns every insight to exactly one
family or to 'other' (judge_rep_banks_self.py). The targeted families are C (Matchstick, chain
equalities), T (MathGAP, sequential transfers) and M (Chess960, checkmate search); the other letters
are the remaining families the model can choose from. jparse reads the JSON object out of a model
reply; kappa is Cohen's kappa and the raw agreement between two label lists."""

import json
import re
import collections

RULES = {
    "matchstick": {
        "C": "chain equality: states that an equation may contain more than one '=' sign (A = B = C is valid), or prescribes a move that turns '-' or '+' into a second '='",
        "N": "numeral moves: moving or rotating sticks within or between numerals (I, V, X), e.g. V<->X, taking an I from one numeral to another",
        "E": "enumeration and verification: list every legal move, compute the numeric gap, check validity or arithmetic",
    },
    "mathgap": {
        "T": "transfers: apply 'X gives N to Y' statements as sequential state updates in narrative order; never treat the statements as one simultaneous system",
        "D": "signed differences: translate 'has N more than' / 'the difference between A and B' into signed equations; get the sign direction right",
        "O": "conflicting statements: which 'has' statement to trust, dependency chain, later statements overwrite earlier ones, ignoring equations off the chain",
        "V": "diverse templates: splits, redistribution, 'increases by N times', 'combined' totals, pre- vs post-split values",
    },
    "chess960": {
        "M": "mate search: look for or verify checkmate before anything else; enumerate the checking squares, king escapes, defenders of the checker",
        "F": "forcing-move ranking: order candidate moves by how forcing they are (check > capture-with-check > free capture > quiet) before material",
        "P": "FEN parsing and bookkeeping: reconstruct the board, count squares, re-derive the piece inventory, restart after a misread",
        "W": "material: win or keep material (capture an undefended piece, recapture, save an attacked piece, attack a rook on the 7th rank)",
    },
}


def jparse(content):
    m = re.search(r"\{.*\}", content or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca = collections.Counter(a)
    cb = collections.Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po
