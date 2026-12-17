"""Rule-based extractor: the offline extractor behind every measured result.

Each rule looks at one clause and may propose one candidate. Rules are ordered
from the most specific to the most general and the first match wins, so a
sentence never yields two memories for the same statement. The extractor is
liberal on purpose: hedged and ephemeral statements are still proposed, flagged,
and left for the durability filter, which keeps that decision in one place.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from agent_memory.extract import lexicon as lx
from agent_memory.extract.rule_common import FORGET, PAST, Clause, Rule, clean_value
from agent_memory.extract.rules_procedural import PROCEDURAL_RULES
from agent_memory.extract.rules_semantic import (
    SEMANTIC_RULES,
    rule_employer,
    rule_role,
    rule_team,
)
from agent_memory.models import ExtractionResult, MemoryCandidate, Turn
from agent_memory.textutil import split_sentences

_CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|,\s+so\s+|,?\s+because\s+|,?\s+(?:and|but)\s+(?=(?:i\b|i'm|i've|i'd|my\b|we\b|"
    r"we're|we've|our\b|please\b|always\b|never\b|don't\b|do not\b|keep\b|use\b|call\b|"
    r"from now on\b)))\s*",
    re.IGNORECASE,
)


class RuleBasedExtractor:
    name = "rules"

    def extract(self, turn: Turn, known_keys: Sequence[str] = ()) -> ExtractionResult:
        result = ExtractionResult()
        if turn.role != "user":
            return result
        date = turn.timestamp.date().isoformat()
        for sentence in split_sentences(turn.text):
            self._sentence(sentence, date, result)
        return result

    def _sentence(self, sentence: str, date: str, result: ExtractionResult) -> None:
        question = sentence.rstrip().endswith("?")
        remember = bool(lx.REMEMBER.search(sentence))
        for part in _CLAUSE_SPLIT.split(sentence.strip()):
            body = lx.LEAD_INS.sub("", part.strip()).strip(" .!?")
            body = re.sub(r"^(?:that|,)\s+", "", body)
            if not body:
                continue
            clause = Clause(quote=sentence, body=body, date=date, remember=remember)
            forget = None if remember else FORGET.match(body)
            if forget is not None and not question:
                result.forget_requests.append(clean_value(forget.group("v"), True))
                continue
            if PAST.search(body):
                continue
            rules = PROCEDURAL_RULES if question else PROCEDURAL_RULES + SEMANTIC_RULES
            if question and not lx.STANDING.search(body):
                continue
            for rule in rules:
                candidate = rule(clause)
                if candidate is not None:
                    result.candidates.append(candidate)
                    result.candidates.extend(_companions(candidate, clause))
                    break


_WORK_RULES: dict[str, Rule] = {
    "user.employer": rule_employer,
    "user.role": rule_role,
    "user.team": rule_team,
}


def _companions(candidate: MemoryCandidate, clause: Clause) -> list[MemoryCandidate]:
    """ "I'm a Y on the Z team at X" states a role, a team and an employer in one clause."""
    if candidate.key not in _WORK_RULES:
        return []
    extras = [rule(clause) for key, rule in _WORK_RULES.items() if key != candidate.key]
    return [extra for extra in extras if extra is not None]
