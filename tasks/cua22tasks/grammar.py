"""Tiny template grammar for instruction paraphrases (no LLM).

Template syntax
  {slot}        filled from keyword arguments (str.format semantics)
  [a|b|c]       alternation, one option picked uniformly; [a|] makes "a" optional
Alternations are expanded *before* slots are filled, so slot values may contain
brackets safely.

A family supplies a list of imperative *clauses* ("sort the table by {col}").
`render()` picks one, expands it and wraps it in one of several politeness frames,
optionally preceded by a context sentence and followed by a save hint.
"""
from __future__ import annotations

import random
import re

_ALT = re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]")


def expand(template: str, rng: random.Random) -> str:
    def pick(m: re.Match) -> str:
        return rng.choice(m.group(1).split("|"))
    prev = None
    while prev != template:
        prev, template = template, _ALT.sub(pick, template)
    return template


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


FRAMES = [
    ("{c}.", True),
    ("Please {c}.", False),
    ("Could you {c}?", False),
    ("Can you {c} for me?", False),
    ("I need you to {c}.", False),
    ("{c}, please.", True),
    ("Help me {c}.", False),
    ("I'd like you to {c}.", False),
]


# clauses that are not bare imperatives only get frames that keep the sentence grammatical
_PREP_START = {"in", "on", "inside", "using", "after", "with", "for", "from", "at", "via", "without"}
_STATEMENT_START = {"the", "column", "i", "please", "slide", "some", "my", "this", "these", "every", "each", "all"}
PREP_FRAMES = [("{c}.", True), ("Please, {c}.", False), ("{c}. Thanks.", True)]
STATEMENT_FRAMES = [("{c}.", True), ("{c}. Thanks.", True), ("{c}. Can you take care of it?", True)]


def frames_for(template: str):
    first = template.lstrip("[").split()[0].split("|")[0].lower() if template.strip() else ""
    if first.startswith("{"):
        # slots that hold a verb ("center", "Bold") read as imperatives; anything else is a noun phrase
        return FRAMES if first in ("{a1}", "{fmt_cap}") else STATEMENT_FRAMES
    if first in _PREP_START:
        return PREP_FRAMES
    if first in _STATEMENT_START:
        return STATEMENT_FRAMES
    return FRAMES


def render(clauses, rng: random.Random, context: str = "", suffix: str = "", **slots) -> str:
    """clauses: list of templates; one is picked. context/suffix are templates too."""
    template = rng.choice(clauses)
    clause = expand(template, rng).format(**slots)
    clause = re.sub(r"\s+", " ", clause).strip()
    frame, cap = rng.choice(frames_for(template))
    if clause.endswith((".", "?", "!")) and frame.startswith("{c}."):
        clause = clause[:-1]
    body = frame.format(c=_cap(clause) if cap else clause)
    parts = []
    if context:
        parts.append(_cap_sentence(expand(context, rng).format(**slots).strip()))
    parts.append(body)
    if suffix:
        s = expand(suffix, rng).format(**slots).strip()
        if s:
            if s.startswith(",") and parts[-1].endswith("."):
                parts[-1] = parts[-1][:-1] + s.rstrip(".") + "."
            else:
                s = _cap(s.lstrip(",. ").strip())
                parts.append(s if s.endswith((".", "?", "!")) else s + ".")
    out = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return re.sub(r"(?<!\.)\.\.(?!\.)", ".", out)


def _cap_sentence(s: str) -> str:
    """Capitalise a sentence start unless it starts with a file name / path (keep its case)."""
    first = s.split(" ", 1)[0] if s else ""
    if "." in first.rstrip(".:,") or first.startswith(("/", "~")):
        return s
    return _cap(s)


def split_templates(clauses, n_dev: int = 1):
    """Last n_dev clause templates are reserved for the dev split (paraphrase hold-out)."""
    if len(clauses) <= n_dev:
        return list(clauses), list(clauses)
    return list(clauses[:-n_dev]), list(clauses[-n_dev:])


def ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
            7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}.get(n, f"{n}th")


def join_and(items) -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
