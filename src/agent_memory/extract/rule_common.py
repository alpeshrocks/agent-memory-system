"""Shared pieces of the rule-based extractor: the clause, text clean-up, builders."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from agent_memory.extract import lexicon as lx
from agent_memory.models import MemoryCandidate, MemoryType
from agent_memory.textutil import tokenize

PROPER = r"[A-Z][\w'&-]*(?:(?:\s+(?:of|de|da|del|la|le|upon|and|&))?\s+[A-Z][\w'&-]+)*"
_ADVERBS = r"(?:\s+(?:just|recently|now|currently|actually|still|finally|also|already|officially))*"
SUBJECT = r"\b(?:I|we)(?:'m| am|'ve| have|'re| are)?" + _ADVERBS
POLITE = r"(?:please |can you |could you |would you |will you |you should |i want you to |i need you to |i'd like you to )*"

_PRONOUNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), replacement)
    for pattern, replacement in (
        (r"\bI'm\b", "they are"),
        (r"\bI am\b", "they are"),
        (r"\bI've\b", "they have"),
        (r"\bI'd\b", "they would"),
        (r"\bI'll\b", "they will"),
        (r"\bI was\b", "they were"),
        (r"\bmyself\b", "themselves"),
        (r"\bmine\b", "theirs"),
        (r"\bmy\b", "their"),
        (r"\bme\b", "them"),
        (r"\bI\b", "they"),
        (r"\bwe're\b", "they are"),
        (r"\bwe've\b", "they have"),
        (r"\bwe\b", "they"),
        (r"\bour\b", "their"),
        (r"\bus\b", "them"),
    )
)
PAST = re.compile(
    r"\b(used to|formerly|previously|back then|in the past|when i was|years ago i)\b", re.IGNORECASE
)
NEGATED_ALTERNATIVE = re.compile(
    r",?\s+(?:not|instead of|rather than|and not)\s+[^,.;]+", re.IGNORECASE
)
FORGET = re.compile(
    r"^" + POLITE + r"(?:forget|delete|remove|erase|scrub|wipe)"
    r"(?:\s+(?:about|everything about|what i said about|what i told you about|that|the fact that|"
    r"what you know about|anything about|all mention of))*\s+(?P<v>.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Clause:
    quote: str
    body: str
    date: str
    remember: bool


Rule = Callable[[Clause], MemoryCandidate | None]


def third_person(text: str) -> str:
    for pattern, replacement in _PRONOUNS:
        text = pattern.sub(replacement, text)
    return text


def clean_value(text: str, keep_clauses: bool = False) -> str:
    value = text.strip()
    trim = lx.REASON_TAIL if keep_clauses else lx.CLAUSE_END
    value = trim.sub("", value)
    previous = None
    while previous != value:
        previous = value
        value = lx.TRAILING_TIME.sub("", value.strip(" .!?,;:")).strip()
    return value


def as_sentence(text: str) -> str:
    text = " ".join(text.split()).strip(" ,;:")
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def slug(text: str, max_words: int = 4) -> str:
    words = [w for w in tokenize(text) if w not in {"the", "a", "an", "my", "their", "of"}]
    return "_".join(words[:max_words]).replace("favorite", "favourite")


def article(noun_phrase: str) -> str:
    return "an" if noun_phrase[:1].lower() in "aeiou" else "a"


def candidate_from(
    clause: Clause,
    memory_type: MemoryType,
    text: str,
    importance: float,
    key: str | None = None,
    value: str | None = None,
    replaces: str | None = None,
    retracts: bool = False,
    ephemeral: bool = False,
) -> MemoryCandidate:
    boosted = min(1.0, importance + (0.2 if clause.remember else 0.0))
    return MemoryCandidate(
        type=memory_type,
        text=as_sentence(text),
        key=key,
        value=value,
        importance=boosted,
        quote=clause.quote,
        replaces_value=replaces or None,
        retracts=retracts,
        hedged=bool(lx.HEDGES.search(clause.body)),
        ephemeral=ephemeral or bool(lx.EPHEMERAL.search(clause.body)),
    )


def semantic_from(
    clause: Clause, text: str, importance: float, **extra: str | None
) -> MemoryCandidate:
    return candidate_from(
        clause,
        MemoryType.SEMANTIC,
        text,
        importance,
        key=extra.get("key"),
        value=extra.get("value"),
        replaces=extra.get("replaces"),
    )
