"""Rules for standing instructions and preferences (procedural memory)."""

from __future__ import annotations

import re

from agent_memory.extract import lexicon as lx
from agent_memory.extract.rule_common import (
    NEGATED_ALTERNATIVE,
    POLITE,
    Clause,
    Rule,
    candidate_from,
    clean_value,
    third_person,
)
from agent_memory.models import MemoryCandidate, MemoryType


def preference_key(text: str) -> tuple[str | None, str | None]:
    """Map a preference to a topic slot so that a later change supersedes it."""
    for topic, pattern in lx.PREFERENCE_TOPICS:
        for match in pattern.finditer(text):
            before = text[max(0, match.start() - 16) : match.start()].lower()
            if before.endswith("-"):
                continue
            if re.search(r"\b(not|instead of|rather than|no|over)\s+(?:\w+\s+)?$", before):
                continue
            return f"user.pref.{topic}", match.group(1)
    return None, None


def _procedural(clause: Clause, text: str, importance: float = 0.7) -> MemoryCandidate:
    key, value = preference_key(text)
    positive = NEGATED_ALTERNATIVE.sub("", text) if key else text
    return candidate_from(
        clause, MemoryType.PROCEDURAL, third_person(positive), importance, key=key, value=value
    )


_ALWAYS = re.compile(r"^" + POLITE + r"(?P<w>always|never) (?P<v>.+)$", re.IGNORECASE)
_STANDING_LEAD = re.compile(
    r"^(?:from now on|going forward|in future|in the future|from here on|by default|as a rule|"
    r"in general)[, ]+" + POLITE + r"(?P<v>.+)$",
    re.IGNORECASE,
)
_STANDING_TAIL = re.compile(
    r"^" + POLITE + r"(?P<v>.+?),? (?:from now on|going forward|in future|by default|every time|"
    r"each time|unless i say otherwise)$",
    re.IGNORECASE,
)
_PREFER = re.compile(
    r"\bI(?:'d| would)?(?: really| much| strongly| generally| usually| always| still| now)* "
    r"(?P<verb>prefer|rather) (?P<v>.+)$",
    re.IGNORECASE,
)
_DONT = re.compile(
    r"^(?:please |and )?(?:don't|do not|stop|quit|avoid|no need to) "
    r"(?P<v>(?:" + lx.ASSISTANT_VERBS + r")\b.+)$",
    re.IGNORECASE,
)
_KEEP = re.compile(
    r"^" + POLITE + r"(?P<k>keep|make) (?:your |the |all |my )?(?P<o>" + lx.OUTPUT_NOUNS + r") "
    r"(?P<v>.+)$",
    re.IGNORECASE,
)
_WHEN = re.compile(r"^(?P<w>when(?:ever)?|if) (?P<c>.+?), " + POLITE + r"(?P<v>.+)$", re.IGNORECASE)
_LIKE_OUTPUT = re.compile(
    r"\bI (?:like|want|need)(?: my| the| all)? (?P<o>"
    + lx.OUTPUT_NOUNS
    + r")(?: to be)? (?P<v>.+)$",
    re.IGNORECASE,
)
_NARRATIVE_START = re.compile(r"^(i|we|it|they|he|she|there|my|the)\b", re.IGNORECASE)


def rule_always(clause: Clause) -> MemoryCandidate | None:
    match = _ALWAYS.match(clause.body)
    if match is None:
        return None
    word = match.group("w").capitalize()
    return _procedural(clause, f"{word} {clean_value(match.group('v'), True)}", 0.8)


def rule_standing(clause: Clause) -> MemoryCandidate | None:
    match = _STANDING_LEAD.match(clause.body) or _STANDING_TAIL.match(clause.body)
    if match is None:
        return None
    return _procedural(clause, clean_value(match.group("v"), True), 0.8)


def rule_prefer(clause: Clause) -> MemoryCandidate | None:
    match = _PREFER.search(clause.body)
    if match is None:
        return None
    verb = "prefers" if match.group("verb").lower() == "prefer" else "would rather"
    return _procedural(clause, f"User {verb} {clean_value(match.group('v'), True)}")


def rule_dont(clause: Clause) -> MemoryCandidate | None:
    match = _DONT.match(clause.body)
    if match is None:
        return None
    value = clean_value(match.group("v"), True)
    lead = "Stop" if value.split()[0].lower().endswith("ing") else "Do not"
    return _procedural(clause, f"{lead} {value}")


def rule_keep(clause: Clause) -> MemoryCandidate | None:
    match = _KEEP.match(clause.body)
    if match is None:
        return None
    if match.group("o").lower() == "it" and not lx.STANDING.search(clause.body):
        return None
    verb = match.group("k").capitalize()
    return _procedural(clause, f"{verb} {match.group('o')} {clean_value(match.group('v'), True)}")


def rule_when(clause: Clause) -> MemoryCandidate | None:
    match = _WHEN.match(clause.body)
    if match is None or _NARRATIVE_START.match(match.group("v")):
        return None
    if match.group("w").lower() == "if" and not lx.STANDING.search(clause.body):
        return None
    return _procedural(
        clause,
        f"{match.group('w').capitalize()} {match.group('c')}, {clean_value(match.group('v'), True)}",
    )


def rule_like_output(clause: Clause) -> MemoryCandidate | None:
    match = _LIKE_OUTPUT.search(clause.body)
    if match is None or match.group("o").lower() in {"it", "things"}:
        return None
    return _procedural(
        clause, f"User likes {match.group('o')} {clean_value(match.group('v'), True)}"
    )


def rule_imperative_standing(clause: Clause) -> MemoryCandidate | None:
    standing = lx.STANDING.search(clause.body) or lx.QUANTIFIED_REQUEST.match(clause.body)
    if not standing or _NARRATIVE_START.match(clause.body):
        return None
    if re.match(r"^(when|if|whenever)\b", clause.body, re.IGNORECASE):
        return None
    return _procedural(clause, clean_value(clause.body, True))


PROCEDURAL_RULES: tuple[Rule, ...] = (
    rule_always,
    rule_standing,
    rule_when,
    rule_dont,
    rule_keep,
    rule_like_output,
    rule_prefer,
    rule_imperative_standing,
)
