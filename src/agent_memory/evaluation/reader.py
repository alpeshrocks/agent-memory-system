"""An extractive reader that stands in for the answering model, offline.

Given a question and the injected context it returns the single context line
that best matches the question. It cannot reason, paraphrase or combine lines,
which is exactly why it is useful here: it shows what the context alone makes
easy to answer, and it is fooled by a stale line the way a careless model is.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_memory.textutil import LexicalIndex, content_terms


@dataclass(frozen=True)
class ReaderAnswer:
    text: str
    line_index: int | None
    score: float


class ExtractiveReader:
    def answer(self, question: str, context: str, prefer_last: bool = False) -> ReaderAnswer:
        lines = [line.strip() for line in context.splitlines() if line.strip().startswith("- ")]
        if not lines:
            return ReaderAnswer(text="", line_index=None, score=0.0)
        index = LexicalIndex([content_terms(line) for line in lines])
        query = content_terms(question)
        scores = [index.score(query, position) for position in range(len(lines))]
        # Ties go to the earliest line, which for a memory context is the best-ranked
        # memory. `prefer_last` flips that for a chronological transcript.
        direction = 1 if prefer_last else -1
        best = max(range(len(lines)), key=lambda at: (scores[at], direction * at))
        return ReaderAnswer(text=lines[best][2:], line_index=best, score=scores[best])
